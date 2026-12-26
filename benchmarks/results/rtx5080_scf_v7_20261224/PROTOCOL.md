# 測定手順と集計の読み方

対象は2026年12月23日付の統合研究計画書第7版（PDFのSHA-256は
`df9abdec8d10250efaae8af4d2fc3c874614fe69a9a33af78b2582a71ddad317`）。
[実装の仕様](../../../docs/ADAPTIVE_SCF_V7.md)と[結果](README.md)を分けて記す。

## 実行条件

- GeForce RTX 5080 1枚（ドライバー595.112.07、利用可能16,303 MiB）、Core i9-10980XE。
  NVIDIA HPC SDK 26.11、CUDA 13.5、HPC-XのOpen MPI、Release、sm_120。
  1ジョブだけを実行し、各系列で別のMPSデーモンを起動する。
  `sessions/<系列名>/metadata.json` の `CUDA_MPS_PIPE_DIRECTORY` が起動を識別する。
- DNAは18 MPI × 2 OpenMP。ランクrを論理CPU r と r+18 に固定。
  Si64、Al108と64サイトの検証系は8 MPI、その他の小セルは4 MPI。
  いずれも2スレッドとし、8・4 MPIでは各ランクを物理コア2rと2r+1に固定する。
  小セルでは `--force-small` を付け、Band GPU切替のサイズ下限を1にする。
  CPUのBLASは1スレッド、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=threads`、
  `OMP_PROC_BIND=true`、`UCX_NET_DEVICES=lo`、スタック16 MiB。
- 段階0a、0′は `d8a728c390d6c1c051e3dec752590be94b0791e4` の同一バイナリ。
  原子Hartree項の扱いはmainに合わせた版。`UH0`、`Utot` と実入力を各ジョブで確認する。
  0b以降は計装と自動選択を含むビルド、保存状態を用いる再生だけは
  `-DOPENMX_TEST_SCF_WIDTH=ON` を使う。実行ファイル・共有ライブラリの識別値は
  [binaries.sha256](binaries.sha256)に収録する。別ビルド、起動、入力の時間を同一の対にしない。
- DNAは [cghelgeo.dat](../../inputs/cghelgeo.dat) の650原子、300 K、1×1×3、
  `scf.criterion 1e-7`、1構造ステップ、Pulay開始23、履歴50を保持。
  指定混合法をRMM-DIISHからRMM-DIISKへ変更し、`System.Name probe`、
  `level.of.stdout 2` に統一。`DATA.PATH` と `scf.eigen.lib` はいったん除いて
  実行スクリプトで指定し直す。他の入力は [adaptive](../../inputs/adaptive/) と
  [inputs](inputs/) を参照。温度はファイル名の末尾が `cold` なら40 K、
  `T300` 等はその温度、指定なしは600 K（DNAを除く）。
- 補正は通常2回。`OASelection legacy`、`ConfirmHorizon 0`、`ConfirmKeep -1`。
  混合精度群で `OPENMX_EIGEN_REFINE` は未設定、積数は
  `OPENMX_EIGEN_REFINE_PRODUCTS` で指定する。4積に限定される形状もあるため、
  旧バイナリの設定表示だけで5積・7積の実行を断定しない。新ビルドは実際の補正完了数を集約する。
  全区間FP64参照で `scf.fp32.enable` と `scf.gemmul8.enable` はoff、
  `OPENMX_CUSOLVER_EMULATION=0`、`OPENMX_EIGEN_REFINE=0` とする。
  これは全SCF反復でオプションの低精度経路を切った設定を指す。
  本家から引き継いだVNA行列の組み立てと力計算の一部のfloat積は参照でも維持する。

## 系列と比較

| 系列 | 条件と用途 |
|---|---|
| E1 | Al 10入力、Si64、Cu4、Fe2、Ni4でA5のTraceを採取。磁性2入力は経路の校正から除く |
| E2 | A5とA5T（Traceあり）をSi64とAl108・600 Kで各5組、DNAで3組。DNAの初回にB5T、K0S-5T、A7を加えE5とする |
| E3 | Si64、Al32・600 Kで通常幅と解除比0、0.005、0.05、0.5、1を各5組 |
| E4 | 非磁性12入力でA7、K0、K0Sを各3組。Al4・40 K、Cu4はB5、K0S-5も追加。Al32・300 K、Al108・900 Kは履歴9の2条件を加えE6とする |
| D0-DNA | 原子Hartree項を戻した後に測定済みのA7、A5、B5、K0S-5各5組。E2通常群の反復幅を確認してから解釈する |
| Thermal、Extra | Traceを使う診断専用群。通常のバンド数と最大64本増やした場合を比較 |
| Cost、Cost2、Cost3 | A5対N0。Profile付きのA5P、N0P、B5Pで推定の負担と省略可能な時間を調べる。Si64とAl32の再測定をCost2、Al32の再々測定をCost3とする |
| Fixed | 通常幅に強制したN0、NSと適応幅のB5、K0S-5。First、Laterは最初の有効予測だけ、またはそれ以外で幅変更を許可。Gain5は予測利得5%を追加要求 |
| Gate | 比の打切り判定を更新し、既知12入力のA5を再診断。ここまでの入力でしきい値を選別 |
| Path | 更新を記録しながらA5、K0S-5、判定だけのShadow5、Auto5、単発判定Single5を比較。一部で遮蔽を許可しないDry5も実行 |
| Auto | 各条件を1回ずつ予熱後2組。Al32・300 K、Al108・900 Kでは履歴長9も比較。末尾Pは別集計 |
| Rescue | Al108・300 Kで、自動切替で収束に至った診断結果を計装なしでも検査。履歴9の通常幅と自動切替も含む |
| Tuned | mainと実験版を同一起動で無作為化する別枠。履歴長7と9を比較。積数だけを変えた効果の推定や主要検定には使わない |
| Hold | 選別に使わなかった温度450 KのCu64とC64。末尾VはTraceと更新照合付きの診断 |
| P01～P03、V01～ | 起動ごとに予熱1組と計時1組。Pは分散の予備調査、Vだけを独立検証に使用 |

E1～E6は14＋26＋60＋120＋3＋12＝235本。Al108・300 KではE1の未収束を受け、
E4の同じ3組に通常幅A5も追加した。追加分、参照、予熱は235本に含めない。
D0-DNAは別起動であり、v7以前の計測をそのまま再利用する。参照・予熱中は
ビルドが重なったため、それらの時間は使わない。

12月24日のCost-DNAは依頼によりAuto5Pの途中で停止した。完了していた参照1本、
予熱2本、比較4本と中断ログを別に保存し、全て集計から除外した。
12月25日に専用MPSを起動し直し、参照から17本を再実行した。両起動のメタデータで
異なるのはMPS用のディレクトリだけ。参照はどちらも50反復で、再起動前後の最大差は
エネルギー4.20×10⁻¹⁵ Ha/原子、力1.00×10⁻¹² Ha/bohrだった。

`A5` は応答推定を行わない通常幅。Traceを付けると通常幅で診断用の推定が入る。
K0は適応幅、K0Sは適応幅と追加遮蔽を許可した条件で、既定の表記は7積。
5積の場合はB5、K0S-5と記す。N0は推定を実行しつつ通常幅、NSはその幅で遮蔽を許可する。
遮蔽の実行は `screen2 > 0`、幅変更は `alpha != alpha0` で数える。
総時間または反復数をYとし、同一起動・同一組で次の差を求める。

- 推定を有効にする費用は Y(N0) − Y(A5)。更新の一致を点検する。
- 幅調整は Y(B5) − Y(N0)。通常幅での遮蔽は Y(NS) − Y(N0)。
- 適応時の遮蔽は Y(K0S-5) − Y(B5)。交互作用はこの差から通常幅での遮蔽差を引く。
- 解除比1でも最初の予測や残差が再び大きくなったときに変更が起きる。N0と区別する。
- `M` は連続する最終FP64確認開始の直前までのSCF回数、`F` は以後の回数。
  各反復が実際に使った精度や求解回数とは別の区分である。

## 保存物と判定

原則として各起動の最初に同じ実行ファイルで全区間FP64参照を1回実行する。
Tunedでは対照側のmainで参照を計算する。
DNAの独立起動群だけは、Cost-DNAの全区間FP64の物理量を共用する。
参照の入力全文、実行ファイル、同梱ライブラリ、PAO/VPS、並列条件、環境、
許容差を検査し、アーカイブ上の参照行のハッシュを固定する。
予熱と主計時は各起動で新たに行い、共用した参照を再度実行本数に含めない。
各組の条件はPythonの `random.Random(seed).shuffle` で無作為化する。
`metadata.json` にシード・予熱回数・実行条件・引数・バイナリのSHA-256を、
`inputs.json.gz` に投入した入力全文を、`runs.json.gz` に順番、所要時間、収束、
エネルギー、全原子の力などの生値を保存する。`steps.json.gz` は反復ごとのバンドエネルギー、
その変化量 `dUele`、残差、該当するときは予測・保護・経路・区間時間の記録。
`dUele` は小数点以下12桁で丸めた印字値であり、印字上の等号から内部の大小関係は
決められない。`last_delta_Uele`、`last_residual`、`criterion` は終了時の出力から
別に収録した。バイナリ再始動用の大規模配列と
標準出力の全文は集計に含めず、ハッシュで原記録を照合する。

`jobs.csv` は参照、予熱を含む全試行。`summary.csv` は各起動・各条件の集計。
`paired.csv` は同じ組での候補−対照。`phase` にtrace、profile、verifyとある診断は
主計時から除く。`wall_s` はMPIプロセス起動からSCF、力、出力、終了を含む総実時間。
GPUメモリーはサンプリングした最大値。1.3倍以上の遅延、異常終了、未収束、許容差超過は残す。
参照が未収束なら、そのジョブとの比較で合格とはしない。実経路に入らなかったものは区別する。
精度は全エネルギー10⁻⁶ Ha/原子、力10⁻⁵ Ha/bohr、化学ポテンシャル10⁻⁶ Ha、
応力10⁻⁶ Ha/bohr³、電子数10⁻⁵、全磁化および各原子磁化の差の2ノルム10⁻⁴ μB、
取得できる場合はサイト占有数10⁻⁴、占有数の固有値2×10⁻⁴とする。
力・応力は成分最大差で調べる。未取得の量は空欄とし、ゼロと区別する。

1起動内の複数組は選別用であり、独立な反復として検定しない。
独立検証では起動ごとの平均対差を1観測とし、予備起動を使って検証規模を決める。
速度改善の差は候補−対照、Aへの退避時の非劣性は候補−1.005×対照。
個別の両側95%区間の上端が0秒を下回るかを調べ、多重比較にはHolm補正を適用する。
合格率低下や別解があれば成功分だけの高速化を主張しない。

## 再現

リポジトリのルートで実行する。集計の再構成はGPU不要。起動単位での検定にはSciPyを使う。

```bash
R=benchmarks/results/rtx5080_scf_v7_20261224
python3 tools/report_scf_v7.py archive "$R"
sha256sum --check --quiet "$R/materials.sha256"
python3 tools/report_scf_v7.py prepare benchmarks/inputs/cghelgeo.dat /tmp/DNA.dat
```

同じCPU配置の1 GPU環境で1起動を再実行する例。`launch/repeat.py` は既定でハッシュと
コマンドを表示し、`--run` を付けると新しいMPSデーモンで実行し投入した入力を照合する。
元の測定に対応するバイナリを指定する。別のCPU構成では先に `launch/bind` を調整する。
再実行では機材やビルドが変わり得るため、当初のDNA計時群でも参照を新たに計算する。
別枠のTunedだけは `--baseline` にmainの実行ファイルが必要。

```bash
python3 "$R/launch/repeat.py" E3-Al32k2 /path/to/original/openmx build/v7-recheck --run
python3 tools/report_scf_v7.py archive build/v7-summary build/v7-recheck/E3-Al32k2
```

CUDAの通常版と再生専用版の構成例。CPU用C++はGCC、デバイス用はCUDA 13.5と
NVIDIA HPC SDK 26.11の組み合わせを用いた。通常版は幅の保存・再生を含まない。
ビルド用ディレクトリは分離し、入力を置く `work` の実行ファイルを上書きしない。

```bash
cmake -S . -B build/v7-cuda -DOPENMX_GPU_BACKEND=CUDA -DOPENMX_GPU_ARCH=sm_120 \
  -DCMAKE_BUILD_TYPE=Release -DOPENMX_WORK_DIR="$PWD/build/v7-cuda/work" -DOPENMX_SCF_BUILD_TESTING=ON
cmake --build build/v7-cuda --parallel 4
cmake -S . -B build/v7-width -DOPENMX_GPU_BACKEND=CUDA -DOPENMX_GPU_ARCH=sm_120 \
  -DCMAKE_BUILD_TYPE=Release -DOPENMX_WORK_DIR="$PWD/build/v7-width/work" -DOPENMX_TEST_SCF_WIDTH=ON
cmake --build build/v7-width --target openmx --parallel 4
```

## 第7版で追加した診断

- `original` は段階0aと0′、`path1` は温度比とバンド数の診断（Thermal、Extra）、
  `width4` はSi64とAl32の再生、`path4` はGate、Fixedと小セルのCost、Cost2、Cost3。
  `path4` は比の区間判定を使う。また手動の占有指定を入力時に保存し、2Tの検査を無効にする。
  `path1` を使った入力に手動指定はない。別の測定系列にまたがる時間差は評価しない。
  `path5` は経路の合意判定に固定経路の情報も含め、診断中もランク間の不一致時に
  通常幅へ退避する版。Path以降の自動切替、Cost-DNA、検証に使う。
  DNAの再生には同じ修正と保存機能を含む `width5` を使う。
  Tunedの対照は `4bcc6dbfe2c1aef20a66cfb92728e763e33f4e2f` のmain。
  `baseline` は履歴7、`baseline9` は履歴9。対照側で精密化や積数を上書きしない。
  実験用の入力キーワードと積数の計数機能も対照には入れない。
- `jobs.csv` の `band_diisk` はBandのGPU求解とRMM-DIISKの組み合わせ、
  `product_path` は補正完了時に通った行列積経路の実測値。`uncounted` は旧版で未計数。
  全スペクトルの補正などで4積のみを通った試行は、5積対7積の比較に使わない。
  `four`、`five`、`seven` は経路別の完了数、`corrections` は実際の補正回数。
  `cold_retry` はウォーム開始からのやり直し、`failed` はFP64等へのフォールバック。
  補正途中で中止した試行を完了件数には加えない。
- `VerifyUpdate` は保護処理後の密度のハッシュ、二乗平均平方根、更新量を記録する。
  同一保存状態の検査ではハッシュの一致を要求する。独立実行の比較では、最初に差が
  現れた反復、変化量、最終密度、停止回、物理量を別々に確認する。
- `Profile` では各反復の各区間でランク間の最大時間を取る。最大のランクは区間ごとに
  異なり得る。総和の時間には先着ランクの待ち時間が入る。格子走査と単純加算しない。
  `checks/eligible.csv` は遮蔽なし、TraceなしのB5Pと強制通常幅N0Pを分けて扱う。
  初回の自然解除を観測した後で `8π √(B/N) / Gmin² ≤ (1 − 10⁻⁶) λ r₀` を満たした
  反復だけで、走査と総和の時間を別々に集計する。直交セルの逆格子の印字値を使う
  事後推定であり、実際の省略で得られた時間ではない。`eligible_scan_pct` の分母は
  その試行の総実時間。判断の目安は0.5%。K0Sで省略することは想定していない。
- `checks/bands.csv` は最大64バンドの追加で2Tの和を点検する。別計算の同じ反復番号を
  比べるため、最初のPulay直前のスペクトルを主に見る。別計算間の差と、1回の計算内での
  未計算部分の上界を区別する。

## しきい値の選別

初版は `Thermal`、比の判定を修正後は `Gate` のうちE4と同じ非磁性12入力だけを使う。
初回判定窓の通常幅A5に含まれる
微分、S、ρ、二乗残差を取り出す。E4の同一組のA7、K0、K0Sについて、全3回とも
合格した経路だけを最速の候補とする。各入力の最速経路との差を最速の秒数で割る。
平均差がその起動内の対差の標準誤差の2倍以下なら同等として超過率をゼロとする。
これは選別用の分解能であり、独立起動による有意差検定ではない。

観測した異なるSの隣接値の中点を列挙する。正で10倍以上離れている場合は幾何平均を使う。
同一の選択を返す組では、観測値までの距離、0・1までの距離、しきい値間隔の半分のうち
最小の値が最大となる組を残す。未合格の入力数、最大超過率、平均超過率、最小距離の
大きさの順で選別する。温度違いは一括し、Al、Cu、Siを一物質ずつ外した場合も調べる。
これは固定経路の時間を当てはめた試算で、選択開始の遅れや途中退避を含まない。
`calibration/choice.json` の選別結果は、未使用セルを投入する前に固定する。
2回連続と単発の判断に同じしきい値を使う。実装の既定値への反映は行わない。

```bash
python3 tools/diagnose_scf_v7.py "$R"
python3 tools/scan_scf_autopath.py "$R/sessions" "$R/calibration-strict"
python3 tools/scan_scf_autopath.py "$R/sessions" "$R/calibration" --diagnostics Gate
```

密度の全要素比較と保存状態からの再生の取り込みには、バイナリ出力が残る元の計算ディレクトリを使う。
再生の要約と反復診断は計算場所を離れても参照できる。

```bash
python3 tools/diagnose_scf_v7.py "$R" --density "$W/runs/E2-Si64k2"
python3 tools/diagnose_scf_v7.py "$R" --replay "$W/replay/Si64" Thermal-Si64k2
```

## 独立検証の事前指定

試験用のしきい値を固定後、Path、Auto、Hold、P、Vの計測前に
[主要比較と乱数シード](design.json)を作成した。この2比較だけを一つの検定群とする。

1. Al108・900 Kで履歴長を9、積数を5にそろえた `Auto5L9 − L9-5` の速度改善。
   検出したい差を5%と置いて必要数を設計する。比較相手は同じ実行ファイルで
   適応機能を切った通常設定。速度改善の検定の境界は0秒。
2. DNAの `Auto5 − 1.005 × A5` の非劣性。差ゼロを仮定して許容幅0.5%で設計。
   各計時でAを選択し、応答推定とランク間不一致がないことを求める。
   時間短縮の検定とはしない。

各入力のMPS起動間で実行順が偏り過ぎないよう、連続2起動のどちらが候補先行かを
無作為に決めた。各起動内で予熱と本計時を別々にシャッフルする。
予備3起動の対差の標本標準偏差を対照の平均で規格化する。分散の不確かさを
見込んで正規分布を仮定した標準偏差の片側80%上限を使い、両側有意水準0.05/2、
検出力80%の非心t分布で独立起動数を見積もる。最小4起動。
計算資源上の当初の上限はAl108が16起動、DNAが10起動。予備測定の開始前、
DNAの自動切替の実行前に、追加で確保できる時間に応じてDNAだけ上限を28に広げた。
[追加の乱数シード](design-extended.json)は同じ乱数列の続きで、既存のシード、
予備数、検定群、許容幅、判定法は変えていない。実行数は上限までの範囲で
予備測定終了後、検証を始める前に確定する。必要数を満たせない場合は
区間を表示しても改善や非劣性の判定を保留する。

検証に使う起動は予備と分離する。通常の対差と検定用の対差について起動ごとの平均を
1観測とする両側95%の個別t区間を示す。検定用の上端が0秒未満で、かつHolm補正後の
両側p値が0.05未満なら当該比較を通過とする。分散ゼロ、数不足、精度不合格などでは
合格としない。予備・検証で個々の実時間、反復数、失敗、遅延も残す。
単一GPUでの結果であり、他の入力、GPUや実行環境の効果を保証しない。

```bash
python3 "$R/launch/design.py" > "$R/design.json"
python3 "$R/launch/design.py" --dna-limit 28 > "$R/design-extended.json"
python3 tools/validate_scf_v7.py "$R/sessions" "$R/design-extended.json" --pilot > "$R/pilot.json"
python3 "$R/launch/design.py" --dna-limit 28 --pilot "$R/pilot.json" > "$R/spec.json"
python3 tools/validate_scf_v7.py "$R/sessions" "$R/spec.json" > "$R/validation.json"
```

### 本検証の実行記録

しきい値、入力、検定群、予熱数、順序を決めた後、12月25日にAl108とDNAの順で
交互に3起動ずつ予備測定した。下記は本検証開始前に固定したファイルのSHA-256。

```text
d0b9eec11375ddc4a1455c742442968e2b2d3fddf556d885ec094041e944b201  pilot.json
38f373a9217f8b555377fe236d1ff87a54fbfe98c3a506aba0ac9ac7a8912149  spec.json
```

同日23時04分（日本時間）から本検証を開始。V01～V04はAl108・900 K、DNAの順で
交互に、V05～V28はDNAだけを各1起動ずつ測る。Al108では各起動の全区間FP64を含め5本、
DNAではCost-DNA参照を用い4本を実行する。共有する参照行の識別値は
`1e4d2314d2bb2741f4f8f2be5c7e795fc1ea92120e448016f8536b1358585ae3`。
本検証の起動数は途中の計時結果によって変更しない。必要数未満の比較は
`validate_scf_v7.py` でHolm補正に渡す値を1とし、個別のp値や区間は参考値として残す。

### 全格子点の照合と再集計

保存した測定データは `tools/report_scf_v7.py archive "$R"` で集計し直せる。
`tools/validate_scf_v7.py` の個別区間と両側p値は、同じ組の2条件の時間を用いて
SciPyの `ttest_rel` でも照合した。DNAの非劣性では対照の各時間を1.005倍する。
全起動のコマンド、入力、実際の計算経路は各セッションの記録を参照。

本検証の最終密度差は元の計算ディレクトリを使い、次の手順で記録した。
`$W/runs` 以下に各起動の非圧縮の `probe_rst` が必要となる。
[最大差と二乗平均平方根](checks/validation-density.csv)は格子点ごとの引き算から求めた。

```bash
PYTHONPATH=tools python3 - "$R" "$W/runs" <<'PY'
import json
from pathlib import Path
import sys
from diagnose_scf_v7 import density
from report_scf_v7 import write_csv

root, raw = map(Path, sys.argv[1:])
specs = json.loads((root / 'spec.json').read_text())
rows = []
for spec in specs:
    for name in spec['validation']:
        pair, = density(root / 'sessions' / name, raw / name)
        rows.append(pair)
write_csv(root / 'checks' / 'validation-density.csv', rows)
PY
```

全32組で通常幅と自動切替の双方のレコードを確認した。
取得対象の全38起動（予備6、本検証32）について、圧縮前の実入力・標準出力と
保管したSHA-256が一致した。主集計、反復の診断表、予備分散、検証規模、
検定結果は保管物から一時ディレクトリに再生成し、各ファイルが一致することを確認した。
