# OpenMX Io

OpenMX のキーワード形式入力ファイル（`System.Name  h2o`、`scf.Kgrid 4 4 1`、`<Atoms.SpeciesAndCoordinates` …
`Atoms.SpeciesAndCoordinates>` のブロック）を読む C++20 ライブラリです。`openmx::io::KeywordFile` が
開いたストリームを所有し、スカラー（論理値・整数・実数・文字列・選択肢）、ベクトル、ブロックの
検索と、記録したエラー数・メッセージを提供します。`openmx::io::KeywordFiles` は元の OpenMX の入れ子
モデルに従い、スタック先頭のファイルを検索します。`error_count()` は open ごとにリセットされます。
`total_errors()` は入れ子のファイルを開いても入力全体のエラーを保持し、本体の `input_errorCount()` が
この値で計算の続行可否を判定します。大域変数も、プロセス終了も、
MPI もありません。本体の `Inputtools.c` はこのライブラリの薄い互換層になりました。

検索規則（各行の最初の空白区切りトークンを、大文字小文字を区別せず同じ長さで比較）、受け付ける綴り
（`on yes true .true. ok` / `off no false .false. ng`）、ベクトル値の
カーソルの進め方、エラーメッセージの文面は、元の `Inputtools.c`（Hiori Kino）のものです。元のソースは
`tests/fixtures/` に凍結し、テストがライブラリとの一致を確かめます。意図的な差は次の 4 点です。

- 1 行の長さに上限がありません（元は 4096 文字で行が分割されました）。
- 文字列の格納先には容量を渡し、入り切らない値はエラーになります（元は無制限にコピーしました）。
- 整数と実数はベクトルの各成分も含め、トークン全体を検査します。`1OO` や `4x` のような
  余分な文字を含む値、範囲外の値、NaN や無限大は入力エラーになります。
- 実数の値が不正なとき、C++ API と C API は他の型と同じく `invalid`（-1）を返します
  （元の `input_double` は 0 を返しました。本体の互換層はその戻り値を保っています）。

CMake 3.25.2 以上と C++20 のコンパイラ・標準ライブラリでビルドできます。
このディレクトリだけを取り出して利用でき、MPI、BLAS、Kokkos、GPU SDK、
OpenMX の実行ファイル・大域変数ヘッダー、ネットワーク接続を必要としません。
コードのライセンスは元の OpenMX と同じです。

## 基底指定文字列

`openmx/io/basis_spec.hpp`（`openmx::io::parse_basis_spec`）と `openmx/io/basis_spec.h`
（`openmx_io_parse_basis_spec`）は、種の定義にある `Si7.0-s2p2d1` 形式（`-` の前が PAO 名、以後は
`s p d f g` の各文字に続く原始動径関数の数（1〜3 桁）。軌道最適化では `s3>2p2>1` のように
`原始>縮約`）を解析し、名前・l ごとの原始数と縮約数・最大 l を返します。`-` のない文字列、`spdfg`
以外の文字、数字でない文字、4 桁目、縮約が許されていないときの `>`、原始数より大きい縮約数は、
元の読取器と同じ文面の診断付きで誤りになります（元の読取器は不正な文字を 0 として数えていました）。
本体の `Input_std.c` の `SpeciesString2int` はこの解析器を呼び、種の表を埋めます。

## 種定義ブロック

`openmx/io/species.hpp`（`openmx::io::read_species_definitions`）と `openmx/io/species.h`
（`openmx_io_read_species_definitions`）は `<Definition.of.Atomic.Species` … `Definition.of.Atomic.Species>`
のブロック（1 行に種名・基底指定・擬ポテンシャル名・省略可能な原子質量）を読みます。行数が期待数と
異なる、3 トークン未満の行がある、閉じタグがない場合は元の読取器の診断文で誤りになり、ブロックがない
場合は（元の読取器と同じく）誤りではありません。本体の `Input_std.c` はこの読取器で種の表を埋め、
`Inputtools.h` の `input_keyword_files()` がそのための入力ファイルのスタックを返します。

## 原子座標ブロック

`openmx/io/atoms.hpp`（`openmx::io::read_atom_definitions`）と `openmx/io/atoms.h`
（`openmx_io_read_atom_definitions`）は `<Atoms.SpeciesAndCoordinates` ブロックを原子ごとの記録
（番号、種名、座標 3 成分、初期の上向き・下向き電荷、非共線のときはスピンと軌道の Euler 角と拘束フラグ、
省略可能な軌道分極の語）として読みます。元の `sscanf` と同じく、行の途中で変換できなくなった場合は
そこまでの項目数 `fields` を返し、残りは既定値のままです（本体はそのとき元の値を保ちます）。
単位変換、角度の乱数摂動と球座標への変換、種名の番号化などの処理は本体の `Input_std.c` に残っています。

## 型付き設定

`openmx/io/settings.hpp` の `openmx::io::read_settings` は、本体の `Input_std.c` と同じ既定値と綴りで
系の構造に関わる設定を 1 つの型 `Settings` に読みます: `System.Name`、`System.CurrrentDirectory`、
`DATA.PATH`、`level.of.stdout`、`scf.SpinPolarization`、`Species.Number` と種定義ブロック、`Atoms.Number`、
`Atoms.SpeciesAndCoordinates.Unit` と原子座標ブロック、`Atoms.UnitVectors.Unit` と単位胞ブロック
（`read_unit_vectors`、C: `openmx_io_read_unit_vectors`。元の `fscanf` と同じく 9 個の数を行をまたいで
読み、9 個目がブロック最後の行にあることを求めます）。不明な選択肢やブロックの形式誤りは最初の診断文
付きで失敗します。入力の残りのスカラーキーワード（約 400）はこの型にまだなく、`KeywordFile` で読みます。

## 計算中の SCF 設定変更

`openmx/io/settings.h` の `openmx_io_read_scf_overrides` はホストランクで
`<System.Name>_SCF_keywords` を 1 回開き、`scf.maxIter`、`scf.criterion`、
`scf.Mixing.StartPulay`、`scf.Min.Mixing.Weight`、`scf.Max.Mixing.Weight`、
`scf.Kerker.factor` を読みます。書かれていない項目は現在値を維持します。
ファイルを開けなければ 0、正常なら 1 を返します。数値の形式や範囲の誤り、負の反復上限・
開始回数・収束条件、読み取りエラーがあるときは −1 を返し、全項目を更新前の値に保ちます。
ファイルは結果にかかわらず `KeywordFile` のデストラクタで閉じます。

## ビルドと外部利用

リポジトリのルートで実行します。

```sh
cmake -S modules/io -B build/io -DCMAKE_BUILD_TYPE=Release
cmake --build build/io --parallel
ctest --test-dir build/io --output-on-failure
cmake --install build/io --prefix "$PWD/build/io-install"

cmake -S modules/io/examples/keywords -B build/io-example \
  -DCMAKE_PREFIX_PATH="$PWD/build/io-install"
cmake --build build/io-example
```

C++ からは `openmx/io/keyword_file.hpp`（`openmx::io::KeywordFile`、`KeywordFiles`）、C からは
`openmx/io/keyword_file.h`（`openmx_io_open`、`openmx_io_int`、`openmx_io_find` など。戻り値の規約は
元の `input_*` と同じ）を使います。

## MD と NEB の反復設定

`openmx/io/optimization.h` の `openmx_io_read_optimization` は反復上限、力の閾値、
DIIS の履歴長・開始位置・切り替え間隔、初期ヘッセ行列、ABC 出力、再開指定をまとめて読みます。
履歴長の既定値は通常の MD で 2、NEB の経路で 3 です。NEB は従来どおり Schlegel の
初期ヘッセ行列を使います。関数は既定値を含め正常に読めた場合に 1 を返し、
不正な場合は出力を変更せず 0 を返します。

## 温度・圧力の制御点

`openmx/io/md_schedule.h` の `openmx_io_read_md_schedule` は `MD.TempControl` と
`MD.CellPressureControl` を読み取ります。速度スケーリングの入力は各点のステップ番号、
間隔、温度（K）、係数です。熱浴と圧力制御ではステップ番号と温度（K）または圧力（GPa）を指定します。
制御点は 1〜29 個で、ステップ番号は昇順、速度スケーリングの間隔は正の整数です。
戻り値は成功時に 1、ブロックがないときに 0、エラー時に −1 です。出力は成功時にだけ更新します。
圧力の単位変換と指定ステップでの補間は呼び出し側が行います。

## 構造最適化の再開

`openmx/io/geometry_restart.h` の `openmx_io_read_geometry_state` と
`openmx_io_write_geometry_state` は `.rst4gopt.SD1`、`.DIIS1`、`.RF1`、
`.BFGS1`、`.EF1`、`.EF2` の補助ファイルを扱います。既存のネイティブ形式で
各項目を順に読み書きします。呼び出し側が初期化した `OpenMXIoGeometryState` のうち、
指定した形式にある項目だけが読み取り成功時に置き換わります。関数は成功時に 1、
長さの不一致や入出力エラーで 0 を返します。MPI ランク間の配布は本体が行います。

## NPT のエネルギー出力

`openmx/io/npt_energy.h` の `openmx_io_append_npt_energy` は `.npt.ene` に 1 行を追記します。
`write_header` は各計算の初回に指定します。速度スケーリング（VS）の時間刻みと質量は
fs と原子質量単位、Nosé–Hoover（NH）の両値は原子単位です。ファイルを閉じる段階まで
成功したときに 1 を返します。

## 最局在ワニエ関数の設定

`openmx/io/wannier.h` の `openmx_io_read_wannier` は `Wannier.Func.Calc`、`Wannier90.fileout`
と、計算を行う場合の `Wannier.*` キーワード（関数の数、外側と内側のエネルギー窓（eV）、初期推定、
投影子座標の単位、k 点格子、殻の数、補間バンドと関数の描画、分離（disentangling）と最小化の
反復設定、重なり行列の読み込み）を `OpenMXIoWannier` にまとめて読みます。既定値、検査の順序、
メッセージの文面は元の `Input_std()` と同じです。内側の窓の上端と下端が一致するときは注記を出して
上端を下端にそろえます。`Wannier.Interpolated.Bands` には `Band.dispersion` の値を渡します。
関数は使える設定で 1、矛盾した指定で 0 を返し、どちらでも出力を書きます。値の書式の誤りは
ほかのキーワードと同じくキーワードファイルのエラー数に数えます。種と単位胞に依存する
`<Wannier.Initial.Projectors` ブロックは本体が読みます。

## 分散力補正の設定

`openmx/io/dispersion.h` の `openmx_io_read_dispersion` は `scf.dftD`、`version.dftD` と、補正を行う
場合の `DFTD.*`、`DFTD3.damp` キーワード（単位、カットオフ、DFT-D2 の減衰と倍率、周期像を数える方向、
DFT-D3 の減衰関数と係数、配位数のカットオフ）を `OpenMXIoDispersion` にまとめて読みます。
既定値、読む順序、メッセージの文面は元の `Input_std()` と同じです。`DFTD.Unit` の既定は AU で、
Ang のときは二つのカットオフを `OPENMX_IO_BOHR_RADIUS_ANGSTROM`（本体の `BohrR` と同じ値）で割って
Bohr にします。`DFTD.scale6` は DFT-D2 の倍率と、DFT-D3 のときの s6 の両方に読みます。
s8、sr6、a1、a2 の既定値は GGA-PBE 用か否かで変わるため、呼び出し側が選びます。
`version.dftD` が 2 でも 3 でもないときは 0 を返し、ほかは 1 を返します。どちらでも出力を書きます。
原子ごとの `<DFTD.periodicity` ブロックは本体が読みます。

## バンドアンフォールディングの設定

`openmx/io/unfolding.hpp` の `openmx::io::read_unfolding` は `Unfolding.Electronic.Band` と、
アンフォールディングを行う場合の参照セル（`<Unfolding.ReferenceVectors`、`<Unfolding.Referenceorigin`）、
エネルギーの窓、原子の対応（`<Unfolding.Map`）、k 点（`Unfolding.Nkpoint`、`<Unfolding.kpoint`、
`Unfolding.desired_totalnkpt`）を読みます。経路（`UnfoldBand.Nkpath`、`<UnfoldBand.kpath`）は
アンフォールディングをしない場合も読みます。値は C の型（`openmx/io/unfolding.h` の
`OpenMXIoUnfolding`、k 点と経路の要素）にまとめ、可変長の表は `std::vector` で返します。
読む順序、既定値、メッセージの文面は元の `Input_std()` と同じです。参照ベクトルと原点は
`Atoms.UnitVectors.Unit` が Ang のとき `OPENMX_IO_BOHR_RADIUS_ANGSTROM` で割って Bohr に、
エネルギーは `OPENMX_IO_HARTREE_EV`（本体の `eV2Hartree` と同じ値）で割って Hartree にします。
参照ベクトルがなければ単位胞、原子の対応がなければ各原子を自分自身に対応させます。
単位胞、原子数、使えない固有値ソルバーの名前は呼び出し側が渡します。メッセージ、k 点の一覧、
経路の一覧は別々の出力先（`OpenMXIoUnfoldingStreams`）に書き、どれも NULL にできます。
戻り値は元の読み取りが入力の最後にまとめて報告していた書式の誤りの数で、元の読み取りが
その場で止めていた入力（負の個数、読めない k 点や経路の行）では -1 です。どちらでも出力を書きます。

## バンドアンフォールディングの出力

`openmx/io/unfolding_output.hpp` の `UnfoldingOutput` はランクごとに作成します。
ディレクトリには末尾の区切りを含めます。`write` には各縮退群の固有値と化学ポテンシャルを
Hartree で渡し、全重みと軌道別重みを各行に書きます。全ランクが `close` に成功した後、
ホストで一度だけ `publish` を実行します。呼び出し側は処理が終わるまで全ランクの
オブジェクトを保持します。モジュールに MPI への依存はありません。

ランク別のファイルと集約用の `.tmp` は排他的に作成します。異常終了後にファイルが残った場合は、
同じ計算名の別ジョブが動いていないことを確認してから、診断に表示された一時ファイルを退避してください。
空のランクも含めて全ファイルを読み、集約先への書き出しを終えてから、結果をファイルごとに置き換えます。
複数のファイルの置き換えや `.EV` への追記を一括で取り消す機能はありません。

## 光学スペクトルの設定

`openmx/io/optical.h` の `openmx_io_read_optical` は、SCF メッシュとスピン指定を受け取り、
`CDDF.*` を `OpenMXIoOptical` に読み込みます。エネルギーは eV で格納します。
読み込みエラー時は 0 を返し、呼び出し側が保持している前回の設定を変更しません。

## 光学スペクトルの出力

`openmx/io/optical_output.hpp` の `openmx::io::write_optical_spectrum` に、
拡張子を除くパス、スピンのチャンネル数、ゼロ周波数を含む行数、行を返す関数を渡します。
関数は 0 から昇順に各行 1 回ずつ呼ばれます。`OpticalRow` のエネルギーは eV、
テンソルの並びは xx、xy、xz、yx、yy、yz、zx、zy、zz です。チャンネル数が 2 の場合、
合計と対角平均の後にスピン別の列が続きます。誘電関数の恒等行列は合計だけに含めます。

全 9 ファイルの書き込みとクローズを終えてから、同じディレクトリ内でファイルごとに
置き換えます。既存の `.tmp` や通常ファイル以外の出力先を見つけた場合は例外を返します。
今回作成した一時ファイルは例外時にも削除します。改名済みの結果は元に戻りません。

## 計算例の実行と比較

`openmx/io/examples.h` の `openmx_io_run_examples` に、コマンド名、計算を行う関数、
その関数に渡すデータを指定します。ファイル一覧を所有するプロセスだけが呼び出します。
計算関数は入力のパスと参照生成の指定を受け取り、成功時に 1 を返します。
本体では `source/Runtest.c` が MPI で入力を配布し、全ランクの成否を返します。

`-runtest*` は各計算の比較結果を `.result.tmp` に書き、全件の完了後に
`.result` として公開します。既存の一時ファイルには上書きしません。
`-maketest*` は計算ごとに参照を検証してから更新します。光学計算では
`.out` と `.df_re`、`.df_im` を先にすべて書き終えてからファイルごとに改名します。
改名自体の途中で失敗した場合、すでに改名したファイルは戻りません。

## 計算ログ

`openmx/io/run_log.h` の `openmx_io_write_run_log` は、入力ファイルと計算中に
出力された各ログを順番に連結し、呼び出し側が集計した計算時間を末尾に出力します。
`times` が空の場合は時間表を省きます。MPI の集約は本体側で行います。
同じ出力先の `.out.tmp` があれば処理を中止し、既存ファイルを保持します。
完了時に `.out` を置き換え、取り込んだログと指定された原子の `.ccs` ファイルを削除します。

## テスト

- `io-run-log` はログの順序、時間表、書き込み失敗時のファイルの保存を検査します。
- `io-examples-*` はコマンドの選択、入力順、進捗、エネルギー・力と追加出力、
  光学応答の最終行、既存ファイルの保護とエラー処理を検査します。
- `io-optical-input` は既定値、スピン、独立メッシュ、桁あふれ、不正入力時の設定保持を検査します。

- `io-optical-output-*` は 9 ファイルの列順、既存ファイルの保護、書き込み途中の
  非有限値、周波数の逆転、行を返す関数からの例外を検査します。

- `io-unfolding-output-*` はランク順と各スピンの書式、空ファイルと欠落の区別、
  名前の衝突時の後始末、不正な軌道情報や経路名の拒否を検査します。

- `io-geometry-restart` は 3 形式のバイト列と復元対象、破損した入力で状態が変わらないことを確認します。
- `io-npt-energy` は NPT の 4 方式でヘッダー、列順、桁数、再開時の追記と書き込み失敗を確認します。
- `io-md-schedule` は 3 形式の制御点と数値・順序・個数・タグの異常を検査します。
- `io-optimization` は MD と NEB の既定値、明示指定、異常入力を検査します。
- `io-wannier` は計算しない場合と既定値、全項目の明示指定、内側の窓の注記、7 種類の矛盾した指定
  （うち 5 種類はメッセージの文面）、書式の誤りの数え方を検査します。
- `io-dispersion` は補正をしない場合、DFT-D2 と DFT-D3（GGA-PBE 用とそれ以外、両方の減衰関数）の既定値、
  Ang の換算を含む全項目の明示指定、不正な版の文面、書式の誤りの数え方を検査します。
- `io-unfolding` はアンフォールディングをしない場合と既定値、Ang と AU の明示指定、書式の誤りの数と
  文面、使えないソルバーでの無効化、その場で止める入力、ラベルの長さの上限を検査します。
- `io-legacy`: 凍結した元の `Inputtools.c` との一致（戻り値、値、エラー数、標準出力に出た診断の文面）。
  大文字小文字、タブ区切り、コメント、値のない行、不正な整数・実数・論理値、接尾辞付きの整数、
  ベクトルの不足、CRLF、`fscanf` / `fgets` + `ungetc` によるブロック読み、入れ子とエラー数の引き継ぎ。
- `io-semantics`: RAII（ムーブ、明示的な close、開けないファイルでの例外）、`block()`、
  メッセージの文面、診断ストリーム、スタックの容量。
- `io-invalid`: NULL や未オープンの状態、容量不足の文字列、空の選択肢。
- `io-species`: 種定義ブロック（質量の有無、タブ始まりの行、コメント、行数の不一致、閉じタグなし、
  不足トークン、C API でブロックがない場合と容量不足）。
- `io-atoms`: 原子座標ブロック（共線・非共線、軌道分極の語、短い行、非共線行の共線読み、不正な番号、
  行数の不一致、ブロックなし、C API）。
- `io-scf-overrides` で省略、部分更新、連続読み込み、不正な値を含む更新の取り消しを検証します。
- `io-settings`: 型付き設定（全項目の読み取り、既定値、ブロックなし、不明な単位、種数の不一致の伝播、
  単位胞ブロックの 8 個・4 行・途中のコメント・1 行 9 個、C API）。
- `io-basis-spec`: 基底指定文字列の文法（有効な例、繰り返し文字、縮約、各種の誤りと診断の文面、C API）。
- `io-c-api`、`io-package-consumer`: C からの利用と、インストールしたパッケージからの利用。
