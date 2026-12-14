# CUDA / HIP / CPU ビルド

このリポジトリから NVIDIA 用 CUDA 版、AMD 用 HIP 版、CPU 専用版をビルドできます。
バックエンドはビルド時に選択し、実行ファイルごとに固定します。
CUDA・HIP・CPU には別々のビルドディレクトリを使用してください。
元の `~/openmx4.0_amdgpu` チェックアウトは不要です。

## 必要なツールと構成

CMake 3.25.2 以上、C++20 対応コンパイラ・標準ライブラリ、Python 3.8 以上、GNU make に加え、選択したバックエンドの
コンパイラ、MPI、数値計算ライブラリが必要です。最初にリポジトリのルートで
使用するバックエンドのサブモジュールを初期化します。HIP は GEMMul8 のみを使い、
FFTW3 には AOCL またはシステム／ユーザー指定のライブラリを使用します。

```sh
# AMD / HIP
git submodule update --init --recursive source/third_party/GEMMul8

# NVIDIA / CUDA（FFTW3 のソースも初期化）
git submodule update --init --recursive
```

ソースアーカイブから依存物を展開済みの場合、そのディレクトリに Git メタデータが
なくてもビルドできます。特に HIP の構築で、使用しない FFTW3 の展開済み
ディレクトリをサブモジュールに変換する必要はありません。

共通ソースは `source/`、AMD 固有の実装と設定は `source/backends/hip/` にあります。
`source/backends/hip/sources.json` が HIP ビルドで置き換えるソースを記録します。
MI300A と Radeon の判定、固有のメモリ管理、ネイティブ FP64 / GEMMul8 の選択は
取り込んだ AMD 実装で処理します。

CPU と GPU の固有値計算は、同じ固定版の ELPA 2026.02.002 を使用します。
`scf.eigen.lib elpa1` は一段階法、`elpa2` は二段階法を CPU 上で実行します。
`OPENMX_GPU=0` で GPU を無効にした場合も新しい ELPA の CPU 経路に切り替わります。
OpenMX が以前内蔵していた古い ELPA のソースとビルドルールは除去しました。

CPU・CUDA・HIP の本体、API、後処理ツールをすべて CMake ターゲットとして構築します。
`source/application_sources.json` が本体の翻訳単位、`cmake/gpu/` がファイルごとの
最適化・オフロード・精度の設定を管理します。コンパイラが生成する依存情報に基づき、
間接的に取り込むヘッダーを変更した場合も対象ファイルを再コンパイルします。
旧ビルドからの初回移行では、新しいビルドディレクトリを使用してください。
Ninja と Unix Makefiles のどちらも使用できます。上流の ELPA は Autotools と GNU make で構築します。
単一構成の CMake ビルドは、種別を省略すると C++ コアも含めて `Release` を使います。
以前の空の `CMAKE_BUILD_TYPE` も再構成時に `Release` となり、最適化なしのコアが
意図せず計算に使われることを防ぎます。明示した `Debug` などの指定は維持します。
`build/<backend>/native/source/` に選択したソースをリンクし、GEMMul8、FFTW、MAGMA、
ELPA/COSMA などの変更される依存ソース・生成物をビルドごとに分離します。
共通アーカイブは `source/third_party/dist/`、AMD 用 MAGMA パッチなどは
`source/third_party/hip/` に保存しています。
選択結果は各ビルドディレクトリの `selected-sources.json` で確認できます。

`core/` の新しい C++ モジュールは CMake が構築し、両本体へ共有ライブラリとして
リンクします。
初回の構成時に Kokkos 5.2.2 を取得して SHA-256 を検証します。オフラインでは
`FETCHCONTENT_SOURCE_DIR_KOKKOS` で展開済みソースを指定できます。
コアの既定値は `OPENMX_CORE_BACKEND=SERIAL` です。PAO 動径変換も GPU で実行する場合は
`CUDA` / `HIP` と、対応するコンパイラ・Kokkos アーキテクチャを指定します。
詳細は [C++ / Kokkos 移行手順](CPP_CORE_MIGRATION.md) を参照してください。
コア単独では Intel の SYCL コンパイラによる `OPENMX_CORE_BACKEND=SYCL` も選択できます。
選択したデバイスに FP64 がなければ動径変換を CPU で実行します。
OpenMX 本体の Intel GPU・Metal バックエンドはまだありません。
対応範囲と検証結果は [2026-10-20 レビュー対応](CODE_REVIEW_20261020.md) に記録しています。

## CPU 専用の本体ビルド

```sh
cmake -S . -B build/cpu -DOPENMX_GPU_BACKEND=CPU \
  -DOPENMX_CPU_COMPILER=GCC -DOPENMX_CPU_MPI=OPENMPI -DOPENMX_CPU_LINALG=OPENBLAS
cmake --build build/cpu --parallel 4
cmake --install build/cpu
```

コア単独の試験用構成に加え、OpenMX 本体の全CPU計算経路をビルドします。
生成物は `build/cpu/openmx` で、自動コピーとインストール先の既定は他のバックエンドと同じです。
CPUの自動コピーでは `work/lib/` のCoreとホストSIMDライブラリも更新し、
以前のGPU版Coreが残っていてもCPU実行ファイルにGPU SDK依存を持ち込まないようにします。
CUDA/ROCm SDK、GPUアーキテクチャ指定、`nvidia-smi`、GEMMul8/COSMA/MAGMA は不要です。
本体は共通のC/C++ソースを通常のコンパイラで構築し、ホストKokkos SIMDも使用します。
`OPENMX_CORE_BACKEND` は `SERIAL`（既定）または `OPENMP` を指定できます。

必要なものは C/C++20・Fortran コンパイラ、同じ実装のMPI（C/C++/Fortran）、OpenMP、
FFTW3のヘッダーとライブラリ、LP64版ScaLAPACK/LAPACK/BLASです。
同梱ELPAの初回構築には autoconf・automake・libtool・m4・make・Python も必要です。
ELPA は GPU版と同じ固定版 `2026.02.002` のアーカイブを検証・展開し、GPUカーネルを無効にして構築します。
ELPA の 2 段階ソルバーの CPU カーネルは、構築ホストが実行できる x86 SIMD カーネル
（SSE/AVX/AVX2/AVX-512、`/proc/cpuinfo` から判定、C カーネルには対応する `-m` フラグ）を汎用カーネルと
一緒に組み込みます（`OPENMX_CPU_ELPA_KERNELS=auto|generic`、CUDA 版では
`GPUSOLVER2_ELPA_KERNELS`）。実行時には `openmx_elpa_cpu.c` が CPU の対応する最速のカーネルを選び、
ELPA 自身の `ELPA_DEFAULT_real_kernel` / `ELPA_DEFAULT_complex_kernel` が設定されていればそれを優先します
（`level.of.stdout >= 2` で選んだカーネルを 1 行報告）。ELPA 自身は CPU を検査しないため、この選択が必要です。
同梱 ELPA は gpusolver2 のスクリプトと同じ `-O2` で構築します。C カーネルを gcc 14 の `-O3` で構築すると
（2026-10-28 に確認）、SSE〜AVX-512 のすべての C カーネルが固有値は正しいまま同一の誤った固有ベクトルを返し、
汎用 Fortran カーネルだけが正しい結果になりました（Fortran 側の `-O3` は無関係でした）。実行時のカーネルは `ELPA_DEFAULT_real_kernel=ELPA_2STAGE_REAL_GENERIC`
などで差し替えて切り分けできます。
既定ソルバーはCPUの `elpa2` です。`elpa1` / `lapack` の入力も使用でき、
GPUソルバーを指定した既存入力はCPUの `elpa2` に切り替えます。

コンパイラ、数値ライブラリ、MPIは独立して指定できます。各組合せには別のビルドディレクトリを使います。

| 選択 | CMake変数 | 値 |
| --- | --- | --- |
| C/C++コンパイラ | `OPENMX_CPU_COMPILER` | `GCC`（gcc/g++）、`CLANG`（clang/clang++）、`ICX`（icx/icpx） |
| 数値ライブラリ | `OPENMX_CPU_LINALG` | `MKL`、`OPENBLAS` |
| MPI実装 | `OPENMX_CPU_MPI` | `INTEL`（Intel MPI）、`OPENMPI` |

```sh
# Intel C/C++ + Intel MPI + MKL
cmake -S . -B build/cpu-icx-mkl -DOPENMX_GPU_BACKEND=CPU \
  -DOPENMX_CPU_COMPILER=ICX -DOPENMX_CPU_MPI=INTEL -DOPENMX_CPU_LINALG=MKL \
  -DOPENMX_CPU_MPI_ROOT="$I_MPI_ROOT" -DOPENMX_CPU_MKL_ROOT="$MKLROOT"
cmake --build build/cpu-icx-mkl --parallel 4
cmake --install build/cpu-icx-mkl

# Clang + OpenMPI + OpenBLAS（Clang用OpenMPの開発パッケージも必要）
cmake -S . -B build/cpu-clang-openblas -DOPENMX_GPU_BACKEND=CPU \
  -DOPENMX_CPU_COMPILER=CLANG -DOPENMX_CPU_MPI=OPENMPI -DOPENMX_CPU_LINALG=OPENBLAS \
  -DOPENMX_CPU_MPI_ROOT=/path/to/openmpi
cmake --build build/cpu-clang-openblas --parallel 4
cmake --install build/cpu-clang-openblas
```

コンパイラ・MPIの既定値 `AUTO` は通常のCMake設定・環境から検出します。
`CMAKE_C_COMPILER` / `CMAKE_CXX_COMPILER` でバージョン付き実行ファイルや絶対パスも指定できます。
同時に `OPENMX_CPU_COMPILER` を指定した場合はコンパイラの系統が一致する必要があります。
Fortranは全C/C++系統でgfortranを既定とし、`CMAKE_Fortran_COMPILER` または `FC` で変更できます。
Intel Fortranを使う場合は `-DCMAKE_Fortran_COMPILER=ifx` を追加します。
MPIのFortranモジュールはコンパイラ固有です。モジュールが利用できなければELPAを `mpif.h` 経路で構築します。
MPIラッパー内部でも選択したコンパイラを使い、本体・ELPA・自動構築するScaLAPACKに揃えます。
異なるMPIの混在、選択と検出結果の不一致、既存ビルドディレクトリ内でのツールチェーン変更はエラーになります。

MKLはLP64のScaLAPACK、実際のFortranコンパイラに合うインターフェース、MPIに合うBLACSを選びます。
MKL自体はsequential版とし、OpenMXのMPI・OpenMPとELPAのMPI並列化を使います。
これによりGCCのlibgomp、Clangのlibomp、Intelのlibiomp5とMKL側の別OpenMPランタイムの混在を避けます。
C・C++・FortranがすべてIntelのコンパイラなら、`-DOPENMX_CPU_MKL_THREADING=INTEL`（新しいビルドディレクトリで）で
スレッド版MKL（mkl_intel_thread）を同じlibiomp5とリンクできます。OpenMXの並列領域の外でScaLAPACK・ELPAが呼ぶBLASが
各ランクのOpenMPスレッドを使い、並列領域の中の呼び出しはMKLの既定どおり1スレッドです。
AMD EPYC 7702（2×64コア）でノードあたり32ランク×4スレッドのとき、650原子のBand（2ノード、SCF 1回と力・応力）は
1194 s→928 s（対角化 946 s→673 s）、2064原子のDC-LNO（8ノード、SCF 5回）は356 s→205 s（対角化 281 s→127 s）、
全エネルギーの差は5e-12 Ha・2e-10 Haでした。逐次MKLのままノードあたり128ランク×1スレッドにすると、
650原子のBandは1800 sで終わらず、さらに遅くなりました。
OpenBLASはLP64版を使用し、pthread版または逐次版を推奨します。OpenMP版を使う場合は本体とランタイムを揃えてください。
数値ライブラリの `AUTO` はOpenBLASを優先し、なければMKLを探します。

OpenBLASにはScaLAPACKが含まれません。OpenMPIでは `scalapack-openmpi` を検出し、
それ以外のインストール済みScaLAPACKは `OPENMX_CPU_SCALAPACK_LIBRARY` または `OPENMX_CPU_SCALAPACK_ROOT` で指定します。
検出できなければ固定版Netlib ScaLAPACK 2.2.3をSHA256で検証し、選択したMPIで自動構築します。
この自動構築にはCMake 3.26以降と初回のネットワーク接続が必要です。
オフラインでは同じ公式アーカイブを `OPENMX_CPU_SCALAPACK_ARCHIVE` で指定できます。
既存ライブラリを必須にする場合は `OPENMX_CPU_BUILD_SCALAPACK=OFF` を指定します。

CPU版はネイティブmakeを呼ばず、`CMAKE_C_FLAGS` / `CMAKE_CXX_FLAGS` と
以下のCMake変数で設定します。`OPENMX_MAKE_OPTIONS` は使用しません。

| CPU用の変数 | 内容 |
| --- | --- |
| `OPENMX_CPU_MPI_ROOT` | 使用するMPIのprefix。ラッパーとmpiexecを同じ `bin/` から選択。Intel MPIでは省略時に `I_MPI_ROOT` も参照。 |
| `OPENMX_CPU_MKL_ROOT` | MKLのprefix。既定は `MKLROOT`。 |
| `OPENMX_CPU_OPENBLAS_ROOT` | OpenBLASのprefix。省略時はシステムから検出。 |
| `OPENMX_CPU_FFTW_INCLUDE_DIR` / `OPENMX_CPU_FFTW_LIBRARY` | FFTW3のヘッダーの場所とライブラリ。通常は自動検出。 |
| `OPENMX_CPU_SCALAPACK_LIBRARY` / `OPENMX_CPU_SCALAPACK_ROOT` | OpenBLAS構成で使うLP64 ScaLAPACKの実体またはprefix。選択したMPI用のものを使用。 |
| `OPENMX_CPU_BUILD_SCALAPACK` / `OPENMX_CPU_SCALAPACK_ARCHIVE` | 未導入時の自動構築（既定ON）とオフライン用の固定版アーカイブ。 |
| `OPENMX_CPU_LINALG_LIBRARIES` | `OPENMX_CPU_LINALG=CUSTOM` でScaLAPACK・LAPACK・BLAS一式をセミコロン区切りで指定。従来の `AUTO` + この指定も使用可能。 |
| `OPENMX_CPU_ELPA_ROOT` | 同じMPI/Fortran構成で作ったCPU版ELPA 2026.02.002の既存prefix。未指定なら同梱版を構築。 |
| `OPENMX_BUILD_JOBS` | 同梱ELPAのmake並列数。CMake本体の並列数は `--parallel` で指定。 |
| `OPENMX_CPU_ELPA_KERNELS` | 同梱ELPAの2段階CPUカーネル。`auto`（既定）は構築ホストのSSE/AVX/AVX2/AVX-512カーネルを汎用カーネルと一緒に組み込み、`generic` は汎用カーネルだけ。 |

CPU構成のオブジェクト・ELPA・生成アダプターはビルドディレクトリに保存します。
`cmake --build build/cpu --target clean` で本体オブジェクトを清掃できます。
ビルド時のソース選択は `build/cpu/cpu-sources.json`、共通ソースの投影は
`selected-sources.json` で確認できます。

構築した数値ライブラリとELPAの実数・複素数経路は次の2 MPI試験で確認できます。

```sh
cmake --build build/cpu --target openmx_cpu_numerics --parallel 4
ctest --test-dir build/cpu -R '^cpu-numerical-toolchain$' --output-on-failure
```

この試験は Cholesky と ELPA1/ELPA2 の固有値に加えて、固有ベクトルの残差 ‖Aq − λq‖ と直交性 QᵀQ = I も検査します
（固有値だけでは 2 段階ソルバーの逆変換カーネルの誤りに気付けません）。

本体依存ライブラリを構築せずにコンパイラ・MPI・ScaLAPACKの組合せだけを調べる場合は、
同じ `OPENMX_CPU_*` 選択肢を `cmake -S tests/cpu_toolchain -B build/toolchain-probe ...` に渡し、
`cmake --build build/toolchain-probe` と `ctest --test-dir build/toolchain-probe --output-on-failure` を実行します。

CPUツールチェーン選択の追加検証では、GCC 13・Clang 18・icx/icpx 2026.0、
OpenMPI 4.1.6・Intel MPI 2021.18、MKL 2026.0・OpenBLAS 0.3.26の全12組合せで、
C/C++20/Fortranのビルドと2 MPIのBLACS・実数/複素数ScaLAPACK試験が成功しました。
Intel MPI + OpenBLAS用ScaLAPACKは固定版2.2.3からの自動構築も検証しています。

GCC + Intel MPI + MKL、Clang + OpenMPI + MKL、icx + Intel MPI + OpenBLASでは
本体もビルドし、各15件の格子・SIMD・数値ライブラリ試験と、
4 MPI×2 OpenMPでのノンコリニアクラスター・コリニアGGAバンド計算を検証しました。
基準値に対する最大エネルギー差は `1.25e-10 Hartree`、最大力成分差は `7.55e-9 Hartree/bohr` です。
icx + ifx + Intel MPI + MKLでもELPA1/ELPA2の実数・複素数試験が成功しました。
Clang用inline定義、ELPAの並列ビルド順序、Intelの混合言語リンクと共有ライブラリの
ランタイム探索も修正しています。ログは `build/cpu-toolchains-20261024/` に保存しています。

2026-10-24 の検証では、GCC 14 / NVHPC Fortran / HPC-X MPI / MKL のホスト構成と、
CUDA/ROCmを入れていない Ubuntu 24.04 の GCC・gfortran 13 / OpenMPI / OpenBLAS 構成で
CPU本体をビルドしました。後者はFFTW3とScaLAPACKもディストリビューションの開発パッケージを使用しています。
ホスト構成の18件、GNU構成の14件の格子・ビルド境界試験、およびCUDA版の全431 CTestが成功しました。

CPUの組み込み `-runtest` は4 MPI×1 OpenMPの1プロセス群で14入力を連続実行し、
`runtest.result` の `diff Utot` は最大 `4.6e-11`、`diff Force` は最大 `1.3e-11` でした。
コリニアGGA／ノンコリニアのクラスター・バンド8組（4 MPI×1/2 OpenMP）を
SIMD化済みGPU実行ファイルのCPU経路と照合し、SCF反復数・格子数が一致、
最大エネルギー差 `9.9e-11 Hartree`、最大力成分差 `1.04e-8 Hartree/bohr` を確認しました。
コリニア4組の出力応力テンソルも一致しています。GNU構成の2組も同じE/F判定閾値 `1e-7` で通過しました。

18 MPI×1 OpenMPでも、ソルバー指定を省略したCPU入力と `gpusolver3` を指定した入力を
インストール済みCPU実行ファイルで計算し、CPU ELPA2の基準値・反復数・格子数と照合しました。
同じ条件の通常CUDA＋MPS経路も基準値との比較に通過しています。
GNU構成ではCoreのビルドディレクトリを隠した環境でも、自動コピー先の実行ファイルと2つの
共有ライブラリだけで実計算を完了し、全4rankの読込み先を確認しました。
再ビルド時のコピー、別prefixへのインストール、`LD_LIBRARY_PATH` に頼らない読込みも確認しています。
検証ログ・入力・比較結果は `build/cpu-build-20261024/` に保存しています。

### ARM/NEON/SVE の検証

Linux AArch64 の GCC/Clang 構成では、NEON に加えてコンパイラが対応する
SVE128・SVE256・SVE512 を別々のオブジェクトとして構築します。
`OPENMX_HOST_SIMD=auto`（既定）または `sve` は、CPU/OSのSVE対応と呼出しスレッドの
現在のベクトル長を調べ、一致するSVE実装を選びます。一致しなければNEONへ戻ります。
スレッドのベクトル長は変更しません。`neon`、`sve128`、`sve256`、`sve512` の明示指定も可能で、
指定した実装が使えない場合は自動選択に戻ります。`scalar` はCoreの逐次実装、
`legacy` は従来のCループです。`level.of.stdout 2` で選択した実装が表示されます。

SVEは `-DOPENMX_CORE_HOST_SVE=OFF`、全SIMDは `-DOPENMX_CORE_HOST_SIMD=OFF` で無効にできます。
SVE専用のビルドフラグは各カーネルにだけ適用し、ディスパッチと本体には適用しません。
Kokkos 5.2.2には必要な半幅FP32・整数変換が揃っていないため、SVEはARM ACLEによる
非公開のKokkos SIMD ABIで実装しています。NEONのFP64→FP32変換はCのキャストと同じ丸めを使用します。
KrylovのSSE互換処理にも移植可能な2要素演算を用意しています。

```sh
# ビルド済みのCPU実行ファイルと work/lib/ の対応するライブラリを使用
python3 tools/validate_arm_cpu.py
```

このスクリプトは通常のSSH端末など、MPI通信とLeakSanitizerを実行できる環境で使用してください。
全CTestに続き、Methane・Cr2（ノンコリニア）・Si8（GGAバンド）・DIA8（Krylov）について
scalar・legacy・NEON・SVEを1 MPI×1 OpenMPおよび4 MPI×2 OpenMPで計算します。
各入力を `scf.criterion 1e-10` の固定構造の単点計算にし、OpenMXのSCF収束報告、正常終了、実際に選択されたSIMD、
原子位置と格子数を確認します。同じ並列度のscalarおよび1 MPIのscalarを基準として、
全エネルギーと全力成分を絶対許容差 `1e-7`（Hartree、Hartree/bohr）で比較します。
元の入力は変更せず、入力・ログ・JSON結果は `build/cpu/arm-validation-<日時>/` に保存します。
`--prepare-only` は入力作成のみ、`--skip-ctest` は実計算の比較のみを行います。
`scf.criterion` はバンドエネルギー変化と密度残差の収束判定に使われ、表示された
`NormRD` の平方根尺度をそのまま `scf.criterion` と比較するものではありません。

DIA8のSIMD比較には既定で `orderN.KrylovH.order 600` を使用します。この入力の
局所問題は492軌道で、実際には500次元までで打ち切られ、全局所空間を含みます。
元の400次元に縮小した基底では、同一scalar設定の反復やMPI/OpenMP並列度の変更だけでも
力が `1e-7 Hartree/bohr` を超えて変わりました。SCF条件を `1e-12` にしても残るため、
基底を縮小した経路の数値感度が示唆されます。600次元指定のSIMD比較はこの400次元での
再現性を保証しません。`--krylov-order 400` で元の条件を検査でき、許容差は同じ `1e-7` のままです。
この基底設定はDIA8の検証用で、一般の系では局所クラスターとKrylov基底の収束確認が必要です。
設定の意味は [OpenMX 4.0のKrylov法の説明](https://www.openmx-square.org/openmx_man4.0/s27_3_krylov.html) を参照してください。

2026-10-26のNeoverse N3（GCC 14、OpenMPI 5、OpenBLAS、SVE128）で、
Methane・Cr2・Si8と上記DIA8の32条件すべてが正常終了・SCF収束し、28組の比較が許容差内でした。
エネルギー差は最大 `3.43e-10 Hartree`、力の差は最大 `7.9e-11 Hartree/bohr` で、
DIA8の8条件だけではエネルギー差は出力桁でゼロ、力の差は最大 `1e-12 Hartree/bohr` でした。
元の400次元では同一scalar、4 MPI×2 OpenMPの3反復間で力が最大 `3.77e-7`、
SCF条件 `1e-12` の2反復間でも最大 `3.75e-7 Hartree/bohr` 変わる制限を記録しています。
単体試験は465件中463件が端末側で成功し、検証スクリプトが誤って渡した `OPENMX_GPU=0` に
影響されたGPU模擬試験2件は設定修正後の再試験で成功しました。追加した検証スクリプトの
回帰試験も成功しています。集約結果は `build/cpu/arm-validation-summary.json`、元のログは
`build/cpu/arm-validation-20261026T134230314902Z/` と
`build/cpu/krylov-probe-20261026T230833984910Z/` に保存しています。

SVEのABI試験はマスク付きロード・ストア・gather/scatterの末尾を保護ページで検査し、
FP64/FP32変換、半幅整数、マスク変換も確認します。ハードウェアの現在のベクトル長で
実行できる実装だけを試験するため、SVE128機での成功はSVE256・512の実行検証を意味しません。

2026-10-29にはDebian 12 / GCC 12.2 / OpenMPI 4.1.4のNeoverse-N3でもCPU版を構築し、
NEON/SVE128の密度・ハミルトニアン積分の選択と、SVEの異種要素間マスク変換を最適化しました。
測定条件と検証範囲は [性能記録](PERFORMANCE_REGRESSION.md#neoverse-n3-の-neonsve128-cpu-経路2026-10-29) に記載しています。
検証JSONには実行ファイル・Coreに加えて `libopenmx_host_simd.so` のSHA-256も記録します。
Debian 12の標準CMake 3.25.1は必要な3.25.2に届かないため、別途用意した新しいCMakeを使用してください。

## GPU ビルド内の CPU SIMD

`Set_Hamiltonian`、`Set_Density_Grid` の CPU 積分と、GPU 容量不足時の
パック済みハミルトニアン積分に Kokkos experimental SIMD を使用します。
Kokkos 5.2.2 の `simd<double>` は既定実行空間が CUDA/HIP/SYCL の場合に幅1になるため、
ホスト側は `basic_simd<double, HostAbi>` で AVX2（4要素）、AVX-512（8要素）、
AArch64 NEON（2要素）を明示し、CPU/OS が利用できるものを実行時に選びます。
対応 ISA がなければスカラーで実行します。

SIMD ヘッダーも `Kokkos_Core.hpp` を取り込むため、単にソースを `LANGUAGE CXX` に
指定するだけでは GPU 用の構成から分離できません。`libopenmx_host_simd` は、同じ固定版
Kokkos ソースを使う独立した SERIAL 構成で、通常の C++20 コンパイラによりビルドします。
Core の GPU 用フラグや ISA フラグを混在させず、Kokkos/C++ シンボルは隠し、
2つの C リンケージ関数と単純な記述子・関数表だけをライブラリ境界で渡します。
ホスト積分に Kokkos の初期化や追加の OpenMP チームは必要ありません。

Core の C++ コンパイラが `nvcc_wrapper` / `hipcc` の場合は、
`-DOPENMX_HOST_SIMD_CXX_COMPILER=/path/to/g++`（または `clang++` / `icpx`）を指定してください。
`-DOPENMX_CORE_HOST_SIMD=OFF` でスカラーだけをビルドできます。
実行時の `OPENMX_SETHAM_SIMD`、`OPENMX_DENSITY_GRID_COL_SIMD`、
`OPENMX_DENSITY_GRID_NC_SIMD` は `scalar` / `avx2` で自動選択を制限できます。
各変数名に `_TRACE=1` を付けた変数で、通常の CPU 積分の選択結果を確認できます。
積分の加算順序は保持し、FMA や水平和による丸め方の変更は行いません。

CUDA・HIP・SYCL の実 SDK で構築した Core のホスト試験では、既定 SIMD が幅1でも
ホスト SIMD が幅8となることと、デバイスを初期化せず CPU 積分できることを確認しました。
これはホスト境界の検証です。今回の実機性能測定は i9-10980XE / RTX 5080 で行い、
AMD / Intel GPU、A100/H100、Apple Silicon の実機性能は未測定です。
測定条件と数値比較は [性能検証](PERFORMANCE_REGRESSION.md#ホスト用-kokkos-simd-2026-10-24) を参照してください。

### ホストカーネル群（kernel families）

同じ私的ライブラリに、格子積分以外のホスト経路のカーネルを「群（family）」として追加しました
（2026-10-25）。1 群 = `core/src/host_<family>_simd.cpp` 1 ソースで、
`core/host_simd/CMakeLists.txt` の `openmx_host_simd_family(<family> ...)` が scalar / AVX2 /
AVX-512 / NEON / SVE128・256・512 の各 ISA 用オブジェクトを同じソースから作り、`host_simd_abi.hpp` が
各オブジェクトに `Vector`（double）/ `IntVector` `FloatVector`（int32 / float、2 倍の幅）/
`IndexVector`（double gather の添字）の明示 ABI と `OPENMX_HOST_SIMD_FACTORY` を与えます。
`host_simd_dispatch.cpp` が群ごとに 1 つの C リンケージ関数 `openmx_host_<family>_kernels(mode)`
で POD の関数表を返し（存在しない ISA は `nullptr`、CPU/OS 判定は `openmx_host_simd_usable`）、
Core の `core/src/<family>_api.cpp` が引数を検査する C ABI
`openmx_core_<family>_<op>(..., int mode)` として `libopenmx_core` から公開します。
`source/` 側は 1 行のシム `source/openmx_core_<name>.h` 経由でこのヘッダーを取り込みます。
Kokkos の型・ISA フラグが C ABI やデバイス翻訳単位へ出ないこと、Kokkos の初期化やデバイスの
初期化を行わないことは `grid` 群と同じです。

方針は 1 つの環境変数 `OPENMX_HOST_SIMD` で決めます（`source/openmx_host_simd.c`、
`openmx_core_host_simd_mode()`）: 未設定 / `auto` / `sve` = 実行できる最も広い ISA、`scalar` /
`avx2` / `avx512` / `neon` / `sve128` / `sve256` / `sve512` = 使えるときその ISA（使えなければ自動）、`legacy`（`off` / `0`）=
元の C ループ。各呼び出し元は `OpenMX_HostSimdMode()==OPENMX_HOST_SIMD_LEGACY` で元のループを
選び、カーネルが形状を拒否したときも元のループへ戻ります。`OPENMX_SETHAM_SIMD` と
`OPENMX_DENSITY_GRID_*_SIMD` が未設定の `grid` 群もこの方針に従います（`legacy` は scalar）。
`level.of.stdout >= 2` で rank 0 が選択結果を 1 行報告します。

| 群 | 対象のホスト経路 | 車線（lanes）の取り方 | 数値 |
| --- | --- | --- | --- |
| `grid` | `Set_Hamiltonian` / `Set_Density_Grid` の格子積分（Codex 実装、第 3 ラウンドで行ポインタの一括解決・行車線の密度変種・ベクトル変換、小さい行は HEAD のカーネル `host_grid_committed.cpp`） | 行列の列 / 格子点 / 密度行列の行 | ISA 間・HEAD と bit 一致 |
| `olg` | `UCell_Box` の重なり格子探索（`OLG_capacity_kernel` のホスト実行、全 rank に GPU がなければ集団ループを省く局所経路、第 1 MD ステップの見積もり側リストの引き渡し、探索と圧縮の一体化） | 全体格子番号 → 中心要素の写像を 16 問い合わせずつ gather（大きすぎる格子は昇順リストの併合） | 整数のみ、GPU カーネルと同一 |
| `vna` | `Set_ProExpn_VNA` の CPU カーネル（Bessel、DS_VNA / VNA23 の k 積分、m 和の複素累積と複素→実変換、HVNA の射影子縮約） | 射影子行・LL・M1・列 n など独立な出力 | 元ループの転写と bit 一致 |
| `force` | `Force4B` の融合トレース（case 1/2 の射影子ブロック、車線被演算子の再利用とタイル化）、`Force3` の格子縮約（点優先）と軌道微分、`dHNL` の共線ブロック | 列 n / 行 m / 密度行列の行 i | 元ループの転写と bit 一致（fp32 積の丸め点も保持）、軌道微分は余弦版（≤1e-12） |
| `energy` | `EH0_TwoCenter` / cutoff の中性原子 2 中心積分の被積分点、`Calc_EXC_EH1` の原子 XC 殻積分、`Band_DFT_Col` の密度行列集計ブロック | 格子点 / Lebedev 点 / 列 j（点和・バンド和は逐次） | 転写と bit 一致（`log` / `exp` / `pow` は車線ごとの glibc） |
| `orbitals` | `SOG_capacity_kernel` のホスト実行（軌道値の格子評価、CPU モードでは `Orbs_Grid` 行へ直接）と Force3 用の軌道微分（厳密版・余弦版） | 同一元素種の連続した格子点 | `SOG_point_eval` / `Get_dOrbitals_work` の転写と bit 一致（余弦版は ≤1e-12） |

各群は `core/tests/test_host_<family>.cpp`（scalar と各 ISA の bit 一致、元ループの転写との
一致、不正引数の拒否）と `core/benchmarks/<family>_*.cpp` を持ちます。

#### デバイスで処理できない段階はホストの SIMD 経路へ（2026-10-26）

各 GPU 段階は、デバイス経路に入る前の判定（作業領域・バッチ・アーカイブの見積もり）で
`OpenMX_HostSimdStageOnHost(stage, need, budget)`（`source/openmx_host_simd.c`）を呼びます。
`mpi_comm_level1` 上の集団呼び出しで、全 rank が同じ位置で呼び、同じ答えを受け取ります。
ある rank のデバイスが使えない、作業領域が収まらない、または収めるのに
`OPENMX_HOST_SIMD_MAX_PIECES`（既定 8）を超える分割が要るとき、その rank はホストに投票し、
1 票でも全 rank がその段階をホストの SIMD 経路で実行します（デバイスと容量回復の集団ループを共有するため）。
デバイスに収まる通常の実行では投票は 0 で、デバイス経路と容量回復は従来どおりです。
デバイス処理が途中で失敗した場合も、集団の整合を保てる範囲で、容量タスクの逐次ホスト本体ではなく
ホストの SIMD 経路で再計算します。`OPENMX_HOST_SIMD=legacy` では、デバイスが使えない場合だけ
ホストへ移る従来の振る舞いです。`level.of.stdout >= 2` で rank 0 が判定を 1 行報告します。

| 段階 | 判定の位置 | ホスト側 |
| --- | --- | --- |
| truncation の重なり格子 | 装置アリーナの見積もり / 純 CPU 入力 / 途中失敗 | 写像形式の探索と圧縮 |
| Set_Orbitals_Grid | 装置部分の一括確保の見積もり / 途中失敗 | `Orbs_Grid` 行への直接書き込み |
| Set_ProExpn_VNA | DS_VNA のバッチ、HVNA アーカイブの常駐、HVNA2/3 のバッチ / 途中失敗 | CPU の SIMD カーネル |
| Set_Hamiltonian | ターン計画・逐次生成タイルの見積もり、DC/Krylov の容量回復 / 途中失敗 | `OpenMX_Grid_Hamiltonian_CPU`（`_Ranges`） |
| Set_Density_Grid | 局所経路の見積もり / 最小の逐次生成チャンクも置けない rank | `OpenMX_Grid_Density_CPU`、借用なし |
| Force3 / Force4B / Force_HNL | トレース・アーカイブの常駐見積もり / 途中失敗 | 軌道微分と縮約、融合トレース、共線 dHNL の SIMD |
| Total_Energy | EH0・Exc0・格子和・双極子・CWF の各バッチ / 途中失敗 | 中性原子の対、XC 殻、ホストの格子和 |
| バンド密度行列 | 密な GPU 固有値ソルバー時の GPU DM の見積もり / 直接試行の辞退。ELPA フォールバック時は既定でホスト（`OPENMX_BAND_GPU_DM=1` で GPU を選ぶと判定を受ける。`legacy` では GPU が既定） | `BandCol_DM_Block`（固有ベクトルを必要ならホストへ戻す） |
| クラスター密度行列、非共線バンドの多 k 点フォールバック | GPU DM の見積もり / 直接試行の辞退 | `ClusterCol_AccumulateDM_CPU`、非共線は `openmx_nc_dm_cpu.h`（全成分を 1 回の走査で集計する `energy` 群の `openmx_core_energy_nc_block`） |
| Set_Nonlocal / Set_OLP_Kin | 最大チャンクの領域 / 1 対の動径作業領域 / 途中失敗 | CPU 経路（動径積分は `vna` 群の SIMD カーネル） |

`OPENMX_HOST_SIMD_PREFER`（段階名の一部のカンマ区切り、または `all`、既定は空）に挙げた段階は、
デバイスに収まっていてもホストに投票します。ホストの SIMD 経路がデバイスより速い機械向けの任意設定です。

nvc 26.9（nvc と nvc++、全最適化レベル）は、OpenMP 並列領域の中で宣言した（または private にした）配列から、
定数の添字でポインター型の要素を読む式を誤ってコンパイルします。`t[0].p`、`t->p`、`d2[0][0].p`、
`double *a[2][2]` の `a[0][0]` などが値ではなくその要素の**アドレス**になります（書き込み、変数の添字、
共有・大域・静的な配列、構造体のスカラー、1 次元のポインター配列は正しい）。ホストの SIMD 経路の
後始末 `free(host_radial[0].rows)` がこれで異常終了したため、ポインターを受け取る関数経由で読む形に
しています。nvc でコンパイルする OpenMP 領域にホストのコードを足すときは、この形の読み出しを避けてください。

HIP 版の上書きファイル（`backends/hip/src/` の Force.c、Set_ProExpn_VNA.c、Set_Nonlocal.c、
Set_Hamiltonian.c、Set_Density_Grid*.c、Set_Orbitals_Grid.c、Band_DFT_Col.c、Band_DFT_NonCol.c、
Cluster_DFT_Col.c、Total_Energy_GPU.c）にも同じ判定とホスト経路を移植しました（Force3 と Force4B の
ホスト SIMD、HVNA の復旧、密度行列のホスト集計など）。この環境には ROCm がないため、HIP 版は
最小限のスタブヘッダーを使った `clang -fsyntax-only` の検査（HIP ビルドが取り込む 23 ファイル、
`-Werror=implicit-function-declaration`）と、ホストで動く HIP 側の検証スクリプトでだけ確認しています。
実行時の動作は AMD GPU での確認が必要です。新しいヘッダーと `openmx_host_simd.c` は HIP の
`sources.json` の `integrated_shared` に登録しています。

## 共通コードとバックエンド境界

CUDA/HIP で重複していた 56 ファイルを `source/` の単一ソースへ統合しました。
HIP の置換リストは 105 件から 49 件になり、共通化した元ファイルは
`source/backends/hip/src/` と `include/` から削除しています。

| 共通部分 | 主なソース |
| --- | --- |
| GPU API とデバイス割り当ての呼び出し | `openmx_gpu_backend.h`、`openmx_gpu_runtime.h`、`openmx_gpu_blas.h`、`openmx_gpu_solver.h`、`openmx_gpu_complex.h`、`openmx_gpu_device.h` |
| メモリ容量判定・作業分割・失敗時の復旧 | `openmx_gpu_workers.c`、`openmx_gpu_views.cpp`、`openmx_gpu_task.c` / `openmx_gpu_task_worker.cpp` / `openmx_gpu_task_cpu.cpp` / `openmx_gpu_task_packet.cpp`、`openmx_gpu_vector.c` / `openmx_gpu_vector_worker.cpp` / `openmx_gpu_vector_packet.cpp`、`openmx_gpu_bilinear.c`、collective 系 |
| 密度行列・密行列変換の GPU カーネル | `openmx_gpu_dm.cu`、`openmx_gpu_transform.cu` |
| 複数 GPU の実行制御・行列積・MAGMA 接続 | `openmx_mgpu_runtime.cu`、`openmx_mgpu_gemm.cu`、`openmx_magma_mgpu.cpp` |
| 数値計算・入力と後処理 | CWF/DMmu 派生ソルバー、ELPA/COSMA 接続、分極、混合、重なり積分、全エネルギーの呼び出し部分、`truncation.c`、`openmx_common.c/h`、`Input_std.c`、`Free_Arrays.c` など |

共通 API はネイティブの関数・型・定数へのコンパイル時の別名です。
実行時の切り替えや追加のデータ転送は行いません。HIP ターゲットが定義する
`__HIP_PLATFORM_AMD__` から `OPENMX_GPU_HIP` を決定します。GPU を使わない
判定コードからも参照できるよう、`openmx_gpu_backend.h` は SDK に依存しません。
明示的なバックエンド識別子も受け付け、未実装の SYCL・METAL・HOST を
CUDA 専用アダプターへ渡すとコンパイルを停止します。
コアの `openmx_accelerator.h` は SDK から独立して、バックエンド、FP64 能力、
メモリモデルを記述します。実行方針は能力とバックエンド別の検証結果に基づきます。

`openmx_gpu_views.cpp` は C++17 の共通転送アダプターです。読み取りビューは同じGPU・peerでは
借用し、それ以外ではデバイス領域を所有します。C++ではmoveとスコープ終了による解放に対応し、
Cでは明示的に解放します。所有領域は確保元のデバイスで解放し、呼び出し元のデバイスを復元します。
peerが使えない転送の一時領域は16 MiBを上限とします。
詳細と検証範囲は [C++移行の第35段階](CPP_CORE_MIGRATION.md#第35段階-共通gpu読み取りビューとデバイス間転送のraii化) を参照してください。

密度行列・密行列変換の一時GPU領域は、`openmx_gpu_memory.hpp` のC++17の型付き所有者が管理します。
管理用のホスト確保や余分なゼロ初期化を行わず、確保元のデバイスで解放します。
読み取りビューも同じデバイス復元・解放の実装を使用します。公開前の失敗で出力を維持する
ワーカーの契約と、GeForce・データセンター・AMDの実行方針は変更していません。
[第36段階の検証](CPP_CORE_MIGRATION.md#第36段階-密度行列密行列変換の一時gpu領域を型付きraiiへ移行) に対象と実機・モデルの範囲を記載しています。

GEMMul8の常駐作業領域もCUDA/HIP共通の `DeviceBuffer` が所有し、CUDAの再利用用行列にも
同じ所有者を使います。キャッシュのヒット時に所有者のためのホスト確保・SDK照会・ゼロ初期化を
追加しません。明示的な解放が失敗した作業領域は保持して再試行し、解放後に呼び出し元のGPUを復元します。
ホスト側のキャッシュ登録がメモリ不足になった場合も既存の容量不足の回復経路へ戻します。
メモリの上限・予約量・ランク共有率、CUDAのprepared行列の有効性判定、MI300A/Radeonと
GeForce/A100向けの演算選択は維持します。キャッシュ表と設定の大域実体は残っています。
[第37段階の検証](CPP_CORE_MIGRATION.md#第37段階-gemmul8の常駐gpuキャッシュの所有化) を参照してください。

範囲タスクはCの制御・MPI通信と、C++17のGPUワーカー・CPU回復・パケット処理に分けています。
GPU領域、一時結果とCSR添字はワーカー呼び出し内の所有者が管理し、通常の解放処理を通らない
終了でも回収します。レイアウトの計算と結果の公開は共通の内部ヘッダーを使用し、CPUの演算順序・
64 MiBの作業分割と通信形式は維持しています。C/C++間はC ABIで接続します。
詳細は [第38段階](CPP_CORE_MIGRATION.md#第38段階-範囲タスクのgpuワーカーと所有権の分離) を参照してください。

CPU回復の作業領域もチャンク内の所有者が管理します。CPUカーネルのC ABI、CSR配置と縮約順序、
64 MiBの分割と確保失敗時の範囲縮小を保ちます。GPU SDKに依存しないC++17のホストモジュールで、
CUDA/HIP固有の状態を持ちません。検証範囲は
[第40段階](CPP_CORE_MIGRATION.md#第40段階-cpuタスクの作業領域をスコープ内の所有へ移行) を参照してください。

パケットの生成とremote側の解釈もSDK不要のC++17へ移しました。C/C++共通の内部wireヘッダーを使い、
16-byteの配置・CSR検証・コピーを保ちます。生成中のパケットとワーカー実行中の結果は所有者が保持し、
通常の失敗で返した結果も含め、Cの通信側がfreeする契約を維持します。
[第41段階](CPP_CORE_MIGRATION.md#第41段階-範囲タスクの通信パケットを所有するモジュールへ移行) に検証範囲を記載します。

ホスト側の履歴を使う重み付きGram積・線形結合も、Cの制御・通信・CPU回復とC++17のGPUワーカーに
分けています。GPU arenaと未公開の部分結果を所有し、添字表はarena内の位置からその都度求めます。
CUDAではNVHPC C++のOpenACC、HIPではClang C++のOpenMP targetを使い、両者のループと指示は
移行前のままです。CPUの算術・通信形式・デバイス別の方針も保ちます。
[第39段階](CPP_CORE_MIGRATION.md#第39段階-ベクトル縮約のgpuワーカーと型付き所有) に検証範囲を記載します。

ベクトルのパケット処理もSDK不要のC++17へ切り出し、ワーカー実行中の結果を所有者が保持します。
wire配置・数値データのコピーと検証を保ち、ヘッダーの余白だけをゼロに統一します。旧パケットの余白も
受理するためwire形式の変更はありません。Cの制御・CPU算術・commitとGPUワーカーは保ち、C側の不要な
OpenACC/OpenMPヘッダーを除去しました。[第42段階](CPP_CORE_MIGRATION.md#第42段階-ベクトル通信パケットの所有とヘッダーの初期化) に詳細を記載します。

コリニアクラスターの永続メタデータは、CUDA/HIPとも明示的な計算コンテキストの資源グループが
所有します。本体・精度制御・深部補助関数・Force前の解放へ借用状態を渡し、破棄時にはその所有元と
状態を受け取るコールバックで同期・解放します。変換済みXの世代番号も計算ごとに持ち、CUDAの
GEMMul8再利用キーには所有元を含めます。既存APIの再利用とは独立したキー空間です。
Cの演算とバックエンドごとの最適化を維持し、状態取得でGPUを初期化しません。GEMMul8等の大域キャッシュ表は今後の移行対象です。
[第43段階](CPP_CORE_MIGRATION.md#第43段階-コリニアクラスターの永続状態を計算コンテキストへ移行) に検証範囲を記載します。

ノンコリニアクラスターの永続状態も同じ計算所有へ移しました。collinear/noncollinearの借用状態をDFTが
受け取り、深部補助関数・精度制御・EDM・scatter・解放へ渡します。密度格子のメモリ不足時の固有ベクトル退避は、
所有元付きの短命なコールバックで要求し、密度格子に暗黙の現在ソルバーを置きません。
CUDAのarenaとHIPのdevice/host保持・MI300A方針を保ちます。
[第44段階](CPP_CORE_MIGRATION.md#第44段階-ノンコリニアクラスターと密度格子のキャッシュ連携を明示化) に詳細を記載します。

バンド両経路も、k点のoverlap・固有ベクトル・精度改善・容量判定を計算ごとの状態へ移しました。
DFTとNEGFの初期バンド計算は、SDK不要のopaque型を借用してソルバーと深部補助関数へ渡します。
HIP NCのプロセス終了コールバックは、MPI終了前に動く所有者の解放へ統一しました。
常駐・直列化・k点が多い経路の保持方針は維持しています。NC DC/DC-LNOの未設定エネルギー成分も
両バックエンドで修正しています。[第45段階](CPP_CORE_MIGRATION.md#第45段階-バンド状態の計算所有と非共線dcの出力契約) を参照してください。

DC・DC-LNO・Krylovも同じ計算所有へ移し、DFTから全7ソルバーへ借用状態を明示しています。
深部の確保・解放と呼び出しpacketも状態を受け取り、現在の所有元を指す可変な別名マクロは撤去しました。
DC-LNOのnode/device群とHIP Krylovのpreflight communicatorはMPI終了前に計算所有者が解放します。
clear/finishは状態を使用する処理が止まり、該当rank群が同じ終了境界に到達してから行います。
実コアの寿命試験と実MPI 4 rankの部分コミュニケータ試験で検証しています。閾値・メモリ判定・再試行・
AMDのGEMMul8既定値は維持します。[第46段階](CPP_CORE_MIGRATION.md#第46段階-dcdc-lnokrylovの永続状態とmpi資源を計算所有へ移行) に範囲を記録します。
全体の同時実行には、残る共通大域状態と共有キャッシュ表の移行が必要です。

OpenACC と OpenMP target の指示、物理メモリ・UUID・GPU 間接続の取得、
ELPA の GPU オプションと HIP 小行列対策はバックエンドごとの分岐に保持しています。
CUDA の弱 FP64 GPU 向け MAGMA FP32 補正と共有 Band グループ、HIP の MAGMA 共通ロック、
入力切り替え時のキャッシュ破棄、GPU 不在時の後処理も元の方針を維持します。
主要 SCF ソルバー、Hamiltonian・密度・軌道・力などの専用実装と、
ツールチェーン・依存ライブラリの構築は引き続きバックエンド別です。

`sources.json` の `shared`、`overrides` と `import_sha256` は変更していない取り込み元を記録し、
共通実装は `integrated_shared` に登録します。取り込み後に改修したバックエンド固有の
実装は `integrated_overrides` に登録し、移植元の不変ファイルと区別します。共通コードを修正すると
両ビルドへ反映されます。既存の HIP ビルドを再開したときも、準備処理が
削除済みの置換ソースへのリンクを共通ソースへ張り替えます。
共通 GPU インターフェースヘッダーの変更も CMake が追跡します。

GeForce の MPS 実行では、入力・出力・作業領域をすべて確保した共通 GPU 処理が、
計算開始前にメモリ確保の排他ロックを解放します。A100/H100 と HIP の既定は
従来の実行方針を維持します。ハードウェアごとの方針、切り替え方法と計測条件は
[性能回帰検証](PERFORMANCE_REGRESSION.md) に記載しています。

GPU 占有ロックには、プロセス内・プロセス間とも待機上限があります。
`OPENMX_GPU_LOCK_TIMEOUT_MS` の既定は `300000`（5分）で、`0` は待機しません。
`OPENMX_GPU_LOCK_DIR` にはロックファイルを置く既存の絶対パスを指定できます。
既定は `/tmp` です。同じユーザーで GPU を共有する全ランク・ジョブから見える、
同じノード内のディレクトリを指定してください。コンテナごとに異なる `/tmp` を
使う構成では、共有したローカルディレクトリへ変更する必要があります。
期限切れやロック取得失敗は診断を出して、その GPU 処理の開始を辞退します。
呼び出し元は既存の容量回復・CPU 経路、または明示的な異常終了を選びます。

## NVIDIA / CUDA

CMake と CUDA 検証ツールは `cmake/cuda-defaults.conf` の既定値を共有します。
NVIDIA HPC SDK 26.11 のコンパイラと MPI を使用し、nvcc・ヘッダー・数学ライブラリ・
ランタイムは別途インストールした CUDA 13.5.1（`/usr/local/cuda-13.5`）から取得します。
SDK 付属の HPC-X は `comm_libs/13.4` にあります。実行時も同じ SDK の
`/opt/nvidia/hpc_sdk/Linux_x86_64/26.11/comm_libs/mpi/bin/mpirun` を使用してください。
以前の CMake キャッシュに旧版の MPI が残っている場合は、再構成時に
`-U 'OPENMX_TEST_MPI*'` を追加すると試験用の MPI を再検出できます。

その構成がインストールされている場合は、リポジトリのルートで次のようにビルドします。
`sm_120` は RTX 5080 の例です。A100 には `sm_80`、H100 には `sm_90` を指定します。

```sh
cmake -S . -B build/cuda \
  -DOPENMX_GPU_BACKEND=CUDA \
  -DOPENMX_GPU_ARCH=sm_120 \
  -DOPENMX_BUILD_JOBS=4 \
  -DGPUSOLVER2_JOBS=4
cmake --build build/cuda --parallel 4
```

数値だけの `120` も指定できます。指定は NVHPC、nvcc、ELPA/COSMA と
Kokkos/CUDA に伝わり、GPU を搭載していないログインノードでも構成できます。
`OPENMX_GPU_ARCH` が未指定または `auto` の場合は、CMake の構成時に
`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` を実行し、
最初の有効な compute capability からアーキテクチャを決定します。
コマンドが存在しない場合、実行に失敗した場合、有効な GPU を認識できない場合は
構成をエラー終了します。キャッシュ済みの `CMAKE_CUDA_ARCHITECTURES` があっても
検出は省略しません。ログインノードなどでは `-DOPENMX_GPU_ARCH=sm_80` のように
計算ノードの GPU に合わせて指定してください。CPU コアだけのビルドは GPU を検出しません。
ホスト用 Kokkos コアと組み合わせて複数の GPU 向けに 1 つの実行ファイルを生成する場合は、
`OPENMX_GPU_ARCH` の代わりに `'-DOPENMX_CUDA_ARCHITECTURES=80;90;120'` と指定します。
CUDA コアでは GPU ごとにビルドディレクトリを分けてください。

別の SDK、CUDA、MPI を選ぶ場合も CMake の `-D` で指定します。
`NVHPC_CUDA_VERSION` はディレクトリ名に合わせてメジャー・マイナーまで（13.5.1 なら
`13.5`）を指定します。構成時には `version.json` があればパッチ番号も表示します。
次のパスは実際のインストール先に置き換えてください。

```sh
cmake -S . -B build/cuda \
  -DOPENMX_GPU_BACKEND=CUDA -DOPENMX_GPU_ARCH=120 \
  -DNVHPC_ROOT=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5 \
  -DNVHPC_CUDA_VERSION=13.2 \
  -DNVHPC_CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/13.2
cmake --build build/cuda --parallel 4
```

分離された CUDA 数学ライブラリには `NVHPC_MATH_DIR`、別の MPI には
`NVHPC_MPI_BIN` と `NVHPC_MPI_LIBDIR` も指定できます。
CUDA 版の MAGMA は、複数 GPU を使う Cluster／Band の密行列固有値計算に必要です。
既定の `-DWITH_MAGMA=auto` では、アーキテクチャの自動検出で GPU が 2 枚以上見えた場合に
MAGMA を構築します。既存のライブラリも利用できます。アーキテクチャを明示した場合、
GPU の枚数は調べません。ログインノードで複数 GPU 向けにビルドする場合は
`-DWITH_MAGMA=1` を、無効にする場合は `-DWITH_MAGMA=0` を指定してください。
MAGMA 2.10.0 は HIP 用に同梱したアーカイブ（SHA-256 を検証）から作るので、ネットワーク接続は不要です。
その構築には CUDA 対応の CMake 3.18 以上が必要です。
gpusolver2 の依存スタックを構築するとき、`build_gpusolver2_stack.sh` は展開した Tiled-MM に
`source/third_party/tiledmm-openmx-gemm-hook.patch` を当てます（元と適用後のファイルの SHA-256 を照合、
再実行時は適用済みとして通過）。この小さなパッチで COSMA の倍精度・複素倍精度タイル積が本体の GEMMul8
ブリッジ（`openmx_tiledmm_dgemm/zgemm`）を呼び、分散変換も他の密行列積と同じ GEMMul8 の方針に従います
（`OPENMX_GS2_GEMMUL8=0` で cuBLAS FP64 のまま）。パッチを変えると COSMA だけを作り直します。
HIP の Tiled-MM（rocBLAS）は変更しません。
サイト別の初期設定は `cmake/sites/` にあります。ログインノードからの例を示します。

```sh
cmake -S . -B build/kugui -C cmake/sites/Kugui.cmake -DOPENMX_BUILD_JOBS=3
cmake --build build/kugui --parallel 3
cmake -S . -B build/pegasus -C cmake/sites/Pegasus.cmake
cmake --build build/pegasus --parallel 12
```

`cmake/sites/Bunshiken.cmake` も同じ構成で使えます。GPU が見えない場合は
計算ノードに合わせて `-DOPENMX_GPU_ARCH` を指定します。

## AMD / HIP

HIP 版には ROCm の clang/clang++、hipcc、flang、OpenMP オフロードが必要です。
MPI とホスト側の数値ライブラリは CMake で独立に選択できます。

| 選択対象 | CMake 変数 | 値（既定値） |
| --- | --- | --- |
| MPI | `OPENMX_HIP_MPI` | `OPENMPI`（既定）、`INTEL` |
| BLAS / LAPACK / ScaLAPACK | `OPENMX_HIP_LINALG` | `AOCL`（既定）、`MKL`、`OPENBLAS` |

6通りの組み合わせをサポートします。OpenBLAS 自体は ScaLAPACK を含まないため、
選択した MPI に対応する ScaLAPACK と組み合わせます。AOCL 付属 ScaLAPACK が
OpenMPI 用の場合、Intel MPI ではそれを流用せず Netlib ScaLAPACK を構築します。
MKL は MPI に対応する LP64 BLACS と逐次版 BLAS/LAPACK を選びます。
OpenMX 自体の MPI/OpenMP 並列化と GPU 処理は引き続き有効です。

本体・ELPA・COSMA・MAGMA に同じ選択を渡します。C/C++ の GPU オフロードには
MPI ベンダーにかかわらず ROCm Clang を使います。MPI ラッパーの既定コンパイラで
置き換わることはありません。Fortran の `mpi.mod` が選択したコンパイラに対応しない
場合、ELPA は `mpif.h` インターフェースを使います。

`-DOPENMX_BUILD_API=ON` では外部呼び出し用の C と Fortran のライブラリも構築します。
HIP 版の `openmx_api_f08` モジュールは、選択した Fortran コンパイラで
`mpi_f08` が使える場合は `type(MPI_Comm)`、使えない場合は `use mpi` などの
整数コミュニケータを `openmx_run` の第1引数に受け取ります。後者の場合は
ビルド時にその旨を表示します。MPI の初期化と終了は呼び出し側で行います。

ROCm 10.1 の AMD APT パッケージでは、`amdrocm10.1` は実行用であり、
HIP ヘッダーと CMake の開発用ファイルを含みません。ビルドには同じバージョンの
開発パッケージも必要です。例えば Radeon RX 9060 XT（gfx1200）では次を使用できます。

```sh
sudo apt install amdrocm-core-dev10.1-gfx1200
```

選択した ROCm の `include/hip/hip_runtime.h` と
`lib/cmake/hip-lang/hip-lang-config.cmake`、hipBLAS/hipSOLVER/rocPRIM/rocThrust の
開発用ファイルが存在することを確認してください。ROCm を更新した場合は、新しい
ビルドディレクトリでコンパイラと依存ライブラリを構築し直します。
`OPENMX_HIP_ROCM_ROOT` はコアとネイティブビルドのコンパイラ、HIP SDK に反映されます。
`OPENMX_CORE_BACKEND=HIP` を使う場合は、対象に合わせて
`CMAKE_HIP_ARCHITECTURES` と Kokkos のアーキテクチャも指定してください。

```sh
# OpenMPI + AOCL（Radeon gfx1200 の例）
cmake -S . -B build/hip-openmpi-aocl \
  -DOPENMX_GPU_BACKEND=HIP -DOPENMX_GPU_ARCH=gfx1200 \
  -DOPENMX_HIP_ROCM_ROOT=/opt/rocm \
  -DOPENMX_HIP_MPI=OPENMPI -DOPENMX_HIP_MPI_ROOT=/path/to/openmpi \
  -DOPENMX_HIP_LINALG=AOCL -DOPENMX_HIP_AOCL_ROOT=/path/to/aocl/aocc \
  -DOPENMX_HIP_AOCC_LIB=/path/to/aocc/lib -DOPENMX_BUILD_JOBS=4
cmake --build build/hip-openmpi-aocl

# Intel MPI + MKL
cmake -S . -B build/hip-intel-mkl \
  -DOPENMX_GPU_BACKEND=HIP -DOPENMX_GPU_ARCH=gfx1200 \
  -DOPENMX_HIP_MPI=INTEL -DOPENMX_HIP_MPI_ROOT="$I_MPI_ROOT" \
  -DOPENMX_HIP_LINALG=MKL -DOPENMX_HIP_MKL_ROOT="$MKLROOT"
cmake --build build/hip-intel-mkl

# OpenMPI + システムの OpenBLAS / ScaLAPACK / FFTW3
cmake -S . -B build/hip-openmpi-openblas \
  -DOPENMX_GPU_BACKEND=HIP -DOPENMX_GPU_ARCH=gfx1200 \
  -DOPENMX_HIP_MPI=OPENMPI -DOPENMX_HIP_MPI_ROOT=/path/to/openmpi \
  -DOPENMX_HIP_LINALG=OPENBLAS
cmake --build build/hip-openmpi-openblas
```

| 変数 | 内容 |
| --- | --- |
| `OPENMX_HIP_ROCM_ROOT` | 開発パッケージを含む ROCm SDK。既定 `/opt/rocm`。 |
| `OPENMX_HIP_MPI_ROOT` | MPI の prefix。同じインストールの C/C++/Fortran ラッパーと `mpiexec` を検出。未指定時は環境変数と `PATH` を検索し、実装を検証。 |
| `OPENMX_HIP_AOCL_ROOT` | AOCL の LP64 prefix（`include/`、`lib/`）。既定は環境変数 `AOCL_ROOT`。 |
| `OPENMX_HIP_AOCL_THREADING` | `OPENMP`（既定）は `libblis-mt`、`SEQUENTIAL` は `libblis` を使用。 |
| `OPENMX_HIP_AOCC_LIB` | AOCC で構築された AOCL が必要とするランタイムのディレクトリ。ROCm の OpenMP より後に検索。 |
| `OPENMX_HIP_MKL_ROOT` | MKL prefix。既定は環境変数 `MKLROOT`。 |
| `OPENMX_HIP_OPENBLAS_ROOT` | OpenBLAS prefix。未指定ならシステムを検索。ILP64 は不可。 |
| `OPENMX_HIP_SCALAPACK_ROOT` / `OPENMX_HIP_SCALAPACK_LIBRARY` | AOCL/OpenBLAS 用の既存 ScaLAPACK prefix／ライブラリ。選択した MPI と Fortran ABI に合うものを指定。 |
| `OPENMX_HIP_BUILD_SCALAPACK` | 適切な ScaLAPACK がなければ Netlib 2.2.3 を構築。既定 `ON`。構築には CMake 3.26 以上が必要。 |
| `OPENMX_HIP_SCALAPACK_ARCHIVE` | オフライン用の ScaLAPACK 2.2.3 ソースアーカイブ。SHA-256 を検証。未指定なら公式リリースを取得。 |
| `OPENMX_HIP_FFTW_ROOT` | FFTW3 prefix。AOCL 選択時は AOCL 内を優先し、それ以外はシステムを検索。 |

MPI・数値ライブラリ・コンパイラを変更するときは、新しいビルドディレクトリを使ってください。
異なる MPI の ScaLAPACK、C/C++/Fortran ラッパーの混在、LP64 以外の BLAS、
CMake と矛盾する旧形式のツールチェーン指定は構成時に拒否します。
既存の `OPENMX_MAKE_OPTIONS` にある `ROCM`、`MPI_HOME`、`AOCL_HOME`、`AOCC_LIB` は
対応する CMake prefix の互換指定として使えます。新しい設定では上記の変数を使います。

初回には GEMMul8、パッチ適用済み MAGMA、ELPA/COSMA もビルドします。
ELPA/COSMA の構築には autoconf、automake、libtoolize、m4、unzip も必要です。
HIP の ELPA は CPU・GPU カーネルを含む OpenMP 版（`libelpa_openmp`）を構築し、
アプリケーションは `MPI_THREAD_SERIALIZED` 以上で MPI を初期化します。
AOCL のスレッド版 BLIS と ELPA は、各 MPI ランクの `-nt` / `OMP_NUM_THREADS` に従います。
CPU 用 ELPA ハンドルの `omp_threads` も明示的に設定します。ELPA の OpenMP 有効化だけでは、
この値は既定の1のままです。GPU 用 ELPA ハンドルのホスト側スレッド数は1を維持します。
`BLIS_NUM_THREADS=1` を設定すると BLAS は1スレッドに制限されます。
`-DOPENMX_HIP_AOCL_THREADING=SEQUENTIAL` で逐次版を選べます。
ROCm の OpenMP ランタイムを先に検索し、選択した MPI・数値ライブラリ・Fortran
ランタイムのパスを実行ファイルに記録します。

小規模な実数・複素数の MPI/BLACS/ScaLAPACK 検証は、本体全体のビルド前にも実行できます。
本体と同じリンク設定によるテストもあり、`LD_LIBRARY_PATH` を外した状態で
読み込まれる MPI ライブラリの実体パスとプロセス間通信を検証します。同じ `OPENMX_HIP_*`
オプションを使って次のテストプロジェクトを構成してください。

```sh
cmake -S tests/hip_toolchain -B build/hip-host-check \
  -DOPENMX_HIP_MPI=INTEL -DOPENMX_HIP_MPI_ROOT="$I_MPI_ROOT" \
  -DOPENMX_HIP_LINALG=MKL -DOPENMX_HIP_MKL_ROOT="$MKLROOT"
cmake --build build/hip-host-check --parallel 4
ctest --test-dir build/hip-host-check --output-on-failure
```

2026-10-25 に Radeon RX 9060 XT（gfx1200）／ROCm 10.1 環境で、上記6構成の
本体ビルドを確認しました。各構成で Methane と Cr2 を4 MPIプロセス×4 OpenMP
スレッド、MAGMA・ELPA2・gpusolver2 で実行し、36件すべてが参照値との比較に
合格しました。最大エネルギー差は1.72×10⁻¹⁰ Ha、全原子の力成分の最大差は
1.63×10⁻¹⁰ Ha/bohrでした（判定許容値はいずれも10⁻⁷）。GPUソルバーでは実際の
GPU呼び出しも確認し、実行時のMPIライブラリが選択したものと一致することを検査しています。

バンドルした ELPA 2026.02.002 には、ROCm flang で `type(c_ptr)` の
割当出力先が誤って渡される場合があるため、構築スクリプトがホスト／デバイスの
割当ラッパーを `integer(c_intptr_t)` 経由に修正します。元アーカイブは変更せず、
ビルド内の ELPA ソースへ再適用可能な形で反映します。対応しないソースでは
構築を停止し、意図しない書き換えを防ぎます。

`cmake` が `PATH` にない場合、以前の依存スタック構築で生成した
`cmake-bootstrap/bin/cmake` など、既存の CMake を絶対パスで利用できます。
次の `CMAKE_BIN` を実際の実行ファイルに置き換え、上記の構成・ビルドコマンドの
`cmake` を `"$CMAKE_BIN"` として実行してください。

```sh
CMAKE_BIN=/absolute/path/to/cmake-bootstrap/bin/cmake
"$CMAKE_BIN" --version
```

CMake 4 系をインストール済みでも古いバージョンが表示される場合は、
`type -a cmake` で実際の検索順を確認してください。例えば `~/bin/cmake` や
`/usr/local/bin/cmake` が、更新した `/usr/bin/cmake` より先に選ばれることがあります。
選んだ実行ファイルで `--version` を確認してから、構成とビルドの両方に同じパスを使います。
シェル設定で古い版の `CMAKE_ROOT` を固定している場合も解除し、各 CMake に
対応するモジュールを自動検出させてください。

外部依存のビルドには、構成時の CMake 実行ファイルを渡します。必要に応じて
`-DMAGMA_CMAKE=/absolute/path/to/cmake` と `-DGPUSOLVER2_CMAKE=/absolute/path/to/cmake`
でそれぞれ指定できます。

## CMake の設定と生成物

| 変数 | 内容 |
| --- | --- |
| `OPENMX_GPU_BACKEND` | `CUDA`（既定）、`HIP`、`CPU`。別バックエンドには別ディレクトリを使用。 |
| `OPENMX_CORE_BACKEND` | 新しい C++ コアの実行空間。`SERIAL`（既定）、`OPENMP`、`CUDA`、`HIP`、`SYCL`。GPU は本体と同じバックエンドを選択。`SYCL` はコア単独で使用。 |
| `OPENMX_CORE_HOST_SIMD` | CPU 格子積分の SIMD 変種を構築。既定は `ON`。`OFF` ならスカラーのみ。 |
| `OPENMX_HOST_SIMD_CXX_COMPILER` | ホスト SIMD 用の通常の C++20 コンパイラ。既定は `CMAKE_CXX_COMPILER`。デバイスコンパイラのラッパーは使用不可。 |
| `OPENMX_BUILD_APPLICATION` | `OFF` なら MPI や GPU SDK を必要としないコア単独ビルド。既定は `ON`。 |
| `OPENMX_GPU_ARCH` | CUDA は `sm_80` / `sm_90` / `sm_120`（数値のみも可）、HIP は `gfx942` / `gfx1200` など。CUDA コアの Kokkos 設定にも反映。CUDA で未指定または `auto` の場合は `nvidia-smi` で自動認識し、検出に失敗したら構成をエラー終了。 |
| `OPENMX_BUILD_JOBS` | 別工程でビルドする依存ライブラリの並列数。既定は `4`。 |
| `OPENMX_MAKE_OPTIONS` | 旧構成用の互換指定。新規構成では個別に `-DNAME=value` を指定。 |
| `OPENMX_BUILD_UTILITIES` | 後処理ツールも既定のビルドとインストールに含める。既定は `OFF`。 |
| `OPENMX_BUILD_API` | C と Fortran のライブラリをビルドする。既定は `OFF`。 |
| `OPENMX_COPY_TO_WORK` | 成功した本体ビルドを作業ディレクトリへコピー。既定は `ON`。 |
| `OPENMX_WORK_DIR` | コピー先。既定はリポジトリの `work`。実行ファイル名は `openmx`。 |
| `CMAKE_INSTALL_PREFIX` | 未指定なら `OPENMX_WORK_DIR` にローカル配置し、実行ファイルは直下の `openmx`。明示指定時は `<prefix>/bin/openmx`。`cmake --install` の `--prefix` でも変更可能。 |

本体の並列数は `cmake --build build/cuda --parallel 8` のように指定します。
別工程で構築する ELPA/COSMA の並列数は
`GPUSOLVER2_JOBS`、CUDA の MAGMA は `MAGMA_JOBS`（既定 3）で指定します。
`GPUSOLVER2_JOBS` を指定しない場合は `OPENMX_BUILD_JOBS` の値を使います。

実行ファイルは `build/cuda/openmx` または `build/hip/openmx` に生成されます。
ビルド成功後、既定では `work/openmx` も自動更新されます。コピーは一時ファイルを
経由して置き換えるため、実行中の古い実行ファイルへ書き込みません。
CUDA/HIP の両方をビルドする場合、最後に成功した側が `work/openmx` になります。
別々のコピー先には `OPENMX_WORK_DIR`、自動コピーの無効化には
`OPENMX_COPY_TO_WORK=OFF` を指定します。
`cmake --build build/hip --target clean` で CMake の生成物を削除できます。
後処理ツールは `cmake --build build/hip --target openmx_utilities --parallel 4` で
まとめてビルドでき、`--target DosMain` のような個別指定にも対応します。
依存ライブラリのみの構築には `--target openmx_gpu_libraries` を指定します。

GPU 版の診断プログラムは本体と同じ MPI・数値ライブラリ・GPU 設定を使います。
次のコマンドは `<ビルドディレクトリ>/diagnostics/` に実行ファイルを生成します。
計算は自動では開始しません。

```sh
# CUDA と HIP の共通ターゲット
cmake --build build/cuda --target bench_dclno_solver openmx_check_elpa --parallel 4
# CUDA 版で MAGMA を有効にした場合の複数 GPU 用検証プログラム
cmake --build build/cuda --target magma-refine-smoke --parallel 4
# HIP の単一プロセス用検証プログラム
cmake --build build/hip --target check_dclno_noncol_gpu check_krylov_gpu --parallel 4
```

HIP の検証用 Python スクリプトには `--cmake-build build/hip` で構成済みのディレクトリを渡します。
`--run` を付けるとビルド後に実機で計算し、LAPACK の参照値と比較します。

コンパイラや依存ライブラリの構成を変更する場合は、新しいビルドディレクトリの使用が確実です。

```sh
# 既定: work/openmx と work/lib/libopenmx_core.so
cmake --install build/cuda
# HIP 版: cmake --install build/hip

# 別の prefix を指定する場合: <prefix>/bin/openmx と <prefix>/lib/libopenmx_core.so
cmake --install build/cuda --prefix "$HOME/.local"
```

`--install` には `cmake -B` で構成したビルドディレクトリを指定します。
上の例では `build` は親ディレクトリなので、`cmake --install build` は失敗します。
`-B build` で構成した場合には `--install build` を使えます。
インストールはビルドを実行しないため、先に `cmake --build` を完了してください。
prefix を指定しない場合は `work/openmx` に配置します。ローカルの配置先は
`OPENMX_WORK_DIR` で変更できます。構成時の `-DCMAKE_INSTALL_PREFIX=...` または
インストール時の `--prefix` で明示指定した場合は、`<prefix>/bin/openmx` に配置します。

既存のビルドに以前の `/usr/local` などの prefix がキャッシュされている場合は、
次のように一度リセットしてからビルド・インストールしてください。

```sh
cmake -S . -B build/cuda -UCMAKE_INSTALL_PREFIX
cmake --build build/cuda --parallel 4
cmake --install build/cuda
```

OpenMX のインストール対象は実行ファイル、`lib/libopenmx_core.so`、
`lib/libopenmx_host_simd.so` です。2つの共有ライブラリを一緒に配置してください。
Kokkos のインストール規則も実行されます。DFT データ、入力ファイル、起動スクリプト、
既存の数値計算ライブラリはコピーしません。実行時に参照するビルド内の依存ライブラリと、
ROCm / CUDA / MPI / AOCL のライブラリ配置を維持してください。

## 実行時の入力パスと MI300A

入力の `DATA.PATH` は実行時の作業ディレクトリから解釈されます。
任意の場所から実行する場合は入力に絶対パスを設定します。

```text
DATA.PATH /absolute/path/to/openmx4.0_gpu/DFT_DATA19
```

既存の `DATA.PATH ../DFT_DATA19` を使う入力は、元の `work/` から実行できます。

```sh
cd work
mpirun -np 1 ../build/cuda/openmx Si8-LNO.dat -nt 1
```

MI300A の GPU 実行では `HSA_XNACK=1` を設定します。ランクごとの CPU 配置を
ROCm 初期化前に固定する起動スクリプトは
`source/backends/hip/tools/mi300a_rank_launcher.py` にあり、HIP ビルド時には
`build/hip/native/tools/` にもコピーされます。スクリプトは OpenMPI のランク情報と
`OPENMX_AFFINITY_DIR` を必要とし、割り当てられた CPU 数と `-nt` の一致を確認します。
次は 24 コアを確保したジョブ内で、絶対 `DATA.PATH` を持つ入力を使う例です。

```sh
export HSA_XNACK=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
export OPENMX_AFFINITY_DIR="$PWD/work/mi300a-affinity-run1"
mpirun -np 8 --map-by ppr:8:node:PE=3 --bind-to core \
  python3 source/backends/hip/tools/mi300a_rank_launcher.py \
  "$PWD/build/hip/openmx" /absolute/path/to/input.dat -nt 3
```

Sirius では [専用 PBS スクリプト](../tools/sirius_openmx.pbs) を使えます。
2026-10-31 以降は CPU/GPU とも 1 APU（24 コア）あたり 8 MPI × 3 OpenMP を既定とし、
4 APU の 1 ノードは 32 MPI × 3 OpenMP、2 ノードは合計 64 MPI × 3 OpenMP です。
AOCL の OpenMP 版 `libblis-mt` を優先し、BLIS のスレッド数もランクあたりの
OpenMP スレッド数に合わせます。Sirius の実行環境では `UCX_TLS=self,cma,rc` と
`HSA_NO_SCRATCH_RECLAIM=1` を既定にしています。前者は CPU/GPU 両方で停止した
UCX MM 転送を外し、後者は ROCm の一時メモリをキューに保持する設定です。
環境変数で明示した値は優先されます。
ビルド手順、4 GPU のローカル MAGMA と 2 ノード 8 GPU の
ELPA/COSMA、数値比較・性能測定は [2026-10-27 の検証記録](../doc/sirius_unified_validation_20261027.txt)
にまとめています。Sirius の古い Autoconf を補う場合、HIP ビルドでも
`-DGPUSOLVER2_TOOL_PATH=/absolute/path/to/autoconf/bin`
を指定できます。複数ノードでは PBS のチャンク数と物理ノード数を区別してください。

C++ コアの HIP 実機検証は [C++ / Kokkos 移行記録](CPP_CORE_MIGRATION.md) の
「AMD 実機検証（2026-10-19）」を参照してください。以下はコア導入前の検証記録です。

2026-10-17 に Radeon RX 9060 XT（gfx1200、1 GPU）、ROCm 7.2.0、
ROCm clang 版 OpenMPI 5.0.9、AOCL 5.2.0 で HIP 版を依存ライブラリから構築し、
4 MPI × 4 スレッド／8 MPI × 2 スレッド（最大 16 CPU コア）で検証しました。
CPU/GPU の数値比較、S 全例、L3 代表例、Cr2 強制 GPU 対角化、ELPA/COSMA、
容量復旧経路の強制試験、同一 MPI プロセス内での S 全例を合わせて 88 計算、CTest 8 件、
追加ホストテスト 19 件が合格しました。小規模 S 例では既定の閾値による CPU 密対角化を
許容し、強制 GPU 例では GPU 固有値分解の実行証跡を別途確認しています。
容量試験は `OPENMX_SETHAM_GPU=0` でエネルギー・双極子の復旧経路に限定しました。
32Si の全段復旧を強制した予備試験は Hamiltonian 積分が遅く、300 秒で終了しました。
その診断ログは試験記録内の `archives/capacity-allpaths-timeout/` に保存し、合格数には含めません。
最終結果は `work/codex_hip_integration_20261017/final/validation-report.txt` と
`final-audit.json` に保存しています。MI300A、物理マルチ GPU、複数ノードでの実行と、
L/L2/L3 全例の実行・性能評価はこの検証に含みません。

## 検証

2026-10-19 の Force 改善では、216 Si、非共線 Cluster、18 MPI × 1 スレッド、
RTX 5080・MPS 有効の同一入力で比較しました。Force は `147.03 s` から `20.85 s`、
VNA の case-1 ローカル計算は `135.22 s` から `9.06 s` に短縮しました。
全 25 SCF 反復と力の計算は正常終了し、変更前との差は全エネルギー `1.03e-12 Ha`、
力の最大成分差 `1.01e-12 Ha/bohr` 以下でした。GPU に全ランク分が同時に収まらない
場合も、1 ランク分が収まれば配列を一度だけ転送して既存の力カーネルで一括計算します。
メモリ確保に失敗した場合は分割計算へ復旧します。比較とログは
`build/build-force-d3-20261019/force-comparison.json` と同ディレクトリに保存しています。

DFT-D3 の C6 補間は、提供された修正版の最大指数を引く処理を取り込みました。
参照値から離れた配位数でも重みのアンダーフローによる C6 の欠落を防ぎ、
エネルギーと力に使う比・配位数微分を保ちます。CUDA/HIP 共通の処理です。
`dftd3-interpolation` は高精度計算と有限差分でこの補間と微分を検証します。

新コアの単体テストは [移行手順](CPP_CORE_MIGRATION.md#テスト) を参照してください。
7ソルバー・混合の状態寿命、密度混合の作業領域と非共線エネルギー出力の12件は、アプリケーションを無効にした
CPUのみの構成でも実行します。SDK呼び出しは模擬し、実際のCメタデータ・終了処理とそのビルドの
C++コアを接続します。MPIのある構成にはDC-LNO/Krylovの実4 rank試験も登録します。
ホストCIの対象とローカル検証は [第47段階](CPP_CORE_MIGRATION.md#第47段階-ソルバー状態の寿命試験をgpu-sdk不要のciへ移行) に記載します。
Hamiltonian混合の履歴も計算ごとの状態として所有し、9件目の寿命試験を追加しています。
GPU常駐・host履歴・増分CPUの切替とworker方針は維持します。
所有・数値比較の範囲は [第48段階](CPP_CORE_MIGRATION.md#第48段階-hamiltonian混合のgpucpu履歴を計算所有へ移行) を参照してください。
新しい共通ヘッダーもHIPの `sources.json` の `integrated_shared` に登録します。
ネイティブのCIは元の `source/` 自体をinclude探索先に加えず、隔離したソースの19単位を構築します。
同じ共有実装の一時数値領域も呼び出し単位のC++所有へ移し、作業行列には連続した型付きビューを使います。
大きな実数領域は既存の上書き用テンソルを再利用し、以前の `calloc` のゼロ初期化は取得ごとに保ちます。
GPU常駐・host履歴・増分CPU・旧CPUの選択とハードウェア別の実行方針は維持します。
試験と実計算の範囲は [第49段階](CPP_CORE_MIGRATION.md#第49段階-hamiltonian混合の一時行列とスレッド作業領域をraiiへ移行) に記載します。
k空間のDIIS/Kerker混合も共有状態を計算所有へ移し、両バックエンドから同じ不透明な状態を渡します。
DGEMV/DGEMMのキャッシュ方針と `OPENMX_MIX_FAST` は維持します。
隔離したネイティブ構築は、この二つの混合実装を含む14単位ずつを検査します。
所有・CPU/GPUの数値比較は [第50段階](CPP_CORE_MIGRATION.md#第50段階-k空間の密度混合状態を計算所有へ移行) を参照してください。
DIIS/Kerkerの一時領域も呼び出し単位のC++所有へ移し、実数・複素数の行列を型付きの連続ビューにしました。
元のLAPACK LU分解、残差の初期化、履歴回転とデバイス別方針を保ちます。
NEGFの分岐と逆行列のモデル試験は、電極付きNEGFの実計算の代わりにはなりません。
[第51段階](CPP_CORE_MIGRATION.md#第51段階-k空間密度混合の一時領域を型付きraiiへ移行) に検証範囲を記録します。
実空間のDIIS/ADIIS/GR-Pulayも、一時行列をC++の呼び出し所有へ移しました。
既存の電子行列の形状を使うため、原子表を再走査する所有ポインタ木を作りません。
通常のCPU経路と高速経路は同じ平坦ビューを借用し、精度・容量の方針を維持します。
[第52段階](CPP_CORE_MIGRATION.md#第52段階-実空間の密度混合を連続した行列の所有へ移行) に数値・所有試験の範囲を記録します。
実空間DIIS/ADIIS/GR-Pulayの非ピボットLUは、SDKに依存しない単一のC++/mdspan実装を共有します。
各workerが作業領域を所有し、旧NVHPC/ROCmの積和の丸め方を3か所の明示的な`std::fma`で保ちます。
他の逆行列方式、デバイス選択、GeForceとA100/H100・AMDの精度/容量方針は維持します。
[第53段階](CPP_CORE_MIGRATION.md#第53段階-実空間密度混合の逆行列を共通のc数値モジュールへ移行) に元の丸め差と修正後の検証を記録します。
KSポテンシャルのRMM-DIISVも、両バックエンドで明示した計算状態と呼び出し所有の作業領域を共有します。
逆FFTの実空間容量、ピボットLAPACK、履歴の高速/旧設定とハードウェア別の実行方針を保ちます。
`Mixing_V.c`は共通実装の区分へ移し、隔離SDK構築は両側の呼び出し元を含む22単位を検査します。
[第54段階](CPP_CORE_MIGRATION.md#第54段階-ksポテンシャル混合の状態と一時行列を計算所有へ移行) に所有・計時・実計算の範囲を記録します。
k空間/KSポテンシャル混合のピボットLUは、明示したnative演算とcontextを受ける共通C++/mdspan実装を使います。
LAPACKのABIと選択は共通のネイティブアダプターに置き、共有コアにBLAS/LAPACKやGPU SDKの依存を加えません。
[第55段階](CPP_CORE_MIGRATION.md#第55段階-ピボットlu逆行列を明示した演算付きのcモジュールへ共通化) に所有と数値・ABIの検証範囲を記録します。
適応混合の上限・連続判定・エネルギー履歴も、両バックエンドが明示した計算コンテキストから借用します。
固定サイズのC++所有値を4混合方式で共有し、別計算への大域履歴の持越しと追加確保を避けます。
単純混合を含め、隔離SDK構築はCUDA/HIP各23単位を検査します。
[第56段階](CPP_CORE_MIGRATION.md#第56段階-適応混合の3大域変数を計算所有の固定サイズ履歴へ移行) に所有・実計算の範囲を記録します。
混合重み・残差履歴も同じ計算所有の値へ移し、入力・各混合方式・Krylov・SCF出力が明示した状態を共有します。
ADIISの状態引数と両backendのKrylovを含め、隔離SDK構築はCUDA/HIP各26単位を検査します。
[第57段階](CPP_CORE_MIGRATION.md#第57段階-混合重みと残差履歴の大域状態を計算所有へ移行) に所有・入力/出力・実計算の検証範囲を記録します。
適応混合8経路の履歴シフトと更新はSDK非依存のC++/mdspanモジュールへ共通化しました。
残差比とKerkerポテンシャルの固定倍率を区別し、nativeの符号・最大値・clampを呼び出しごとに受け取ります。
CUDA/HIP各26単位、新モジュールのsm_80/gfx942コンパイル、両nativeコンパイラと固定コアのビット比較を確認しています。
詳細は[第58段階](CPP_CORE_MIGRATION.md#第58段階-適応混合の更新処理をcmdspanへ共通化)に記録します。
電子エネルギーの5大域値も計算所有へ移し、両backendのDFT/バンドと各混合・SCF/MD出力を明示して接続しました。
隔離SDK検査はRuntest/API・MD・エネルギー分解を含む各34単位です。所有・MD/restartと未検証範囲は
[第59段階](CPP_CORE_MIGRATION.md#第59段階-電子エネルギーの5大域値を計算所有へ移行)に記録します。
全エネルギーの19内訳も計算所有に移し、両DFTの転記/加算順・SCF/MD出力を維持しました。
無確保の所有取得、通常/Solver=12形式の出力とMD/restartを検査しています。
[第60段階](CPP_CORE_MIGRATION.md#第60段階-全エネルギーの19内訳を計算所有へ移行)に検証範囲を記録します。
全エネルギー・イオン運動エネルギー・圧力体積項も計算所有に移し、CUDA/HIPのDFTと
MD・Stress・出力・XANES・NEBへ明示的に渡しています。SDK検査は初期化などを含む40単位へ拡張しました。
[第61段階](CPP_CORE_MIGRATION.md#第61段階-全エネルギーイオン運動エネルギー圧力体積項の所有)に検証範囲を記録します。
温度とNosé–Hooverの6状態も計算所有へ移し、MD・出力・継続入力に明示的に渡しています。
SDK検査は継続入力出力を含む各41単位です。CPU/GPUで非零熱浴状態を読み戻すMD継続計算も確認しました。
[第62段階](CPP_CORE_MIGRATION.md#第62段階-温度とnoséhoover状態の所有)に検証範囲を記録します。
化学ポテンシャルとXANES用の計3値もC++計算所有に移し、両バックエンドの主要ソルバーと出力に渡しています。
CUDA/HIPのSDK検査はCWF・解析も含む各74単位です。CWF出力で見つかった既存不具合とDIISの反復数差は
[第63段階](CPP_CORE_MIGRATION.md#第63段階-化学ポテンシャルの計算単位の所有)に、合格した範囲とともに記録しています。
非共線クラスターCWFの共役・投影修正と17個の一時バッファのRAII所有は、両バックエンドで共通のソースを使います。
[第64段階](CPP_CORE_MIGRATION.md#第64段階-非共線クラスターcwfの投影と一時領域)では変更単位を両SDKで検査し、
RTX 5080/CPUのAO・HO・MO実計算も確認しました。AMD実機での検証は別途必要です。
コリニアCWFも16バッファをinvocation所有へ移し、共通4ソースの未使用GPUキャッシュを除去しました。
[第65段階](CPP_CORE_MIGRATION.md#第65段階-コリニアcwfの一時領域と未使用gpu状態の除去)は361 CTestと変更4単位の両SDK検査を通過しています。
18組のSCF比較と20回の対照を記録し、hoppingの不一致5組は既存の再現性調査として継続しています。
CWFのグリッド・記述子60個もC++計算所有へ移し、共通の16関数へ型付きビューを渡しています。
[第66段階](CPP_CORE_MIGRATION.md#第66段階-cwfグリッド記述子60大域の計算所有)は367 CTest、4ホスト構成とCUDA/HIP各74単位を通過しました。
92組のSCF比較・CWFバンドのFourier整合性を確認し、hopping要素の不一致14/28組は再現性調査として保持しています。
バンドCWFの14個の静的ポインタと計73種類の一時領域も、共通Cソースから呼ぶC++ invocationの所有へ移しました。
Hop/TB_Hoppingと共線WFsを連続領域へ置き換え、C99 complexを扱えるSDK非依存ビューを使用します。
[第67段階](CPP_CORE_MIGRATION.md#第67段階-バンドcwfの永続一時領域とホッピング配列)は374 CTest・ホスト4構成・両SDK各74単位を通過しました。
GeForce向けとA100/H100向けの既存の実行方針・カーネルは維持し、AMD実機性能は主張しません。
68組の収束SCF比較と40バンド出力の内部整合性を確認し、hopping要素20/44組の不一致を保持しています。

バンドCWFの深部通信・バンド固有値用領域も共通invocationの所有に移し、両モジュールの数値領域のmalloc/freeを除去しました。
[第68段階](CPP_CORE_MIGRATION.md#第68段階-バンドcwfの深部作業領域と経路補間)では1点経路のゼロ除算と不要な点の対角化も修正しています。
375 CTest・ホスト4構成・両SDK各74単位、68組の収束比較と1点区間を含む6件、46バンド出力を検証しました。
既存のGeForce/A100/H100向けカーネルと選択方針は維持し、AMD実機性能やhopping再現性の解決は主張しません。

CWFの電荷・エネルギー・評価関数も計算コンテキストのRAII所有へ移し、CPU/CUDA/HIPから明示的な平坦ビューを渡します。
[第69段階](CPP_CORE_MIGRATION.md#第69段階-cwfの電荷エネルギー評価関数の所有)では本体382 CTest・ホスト4構成・両SDK各74単位と128組の収束比較を確認しました。
CWF無効時には追加lookup/確保を行いません。既存のデバイス別の最適化方針を保ち、CWF分解値・hoppingの既存の不一致は継続して記録しています。

COSTAの非prefix互換アーカイブによるScaLAPACK関数の暗黙の置換は、CUDA/HIPの標準リンクから外しました。
明示的な`cosma_`/`costa_`経路を維持し、vendorのSVD内部の転置・再分配を置換しません。
[第70段階](CPP_CORE_MIGRATION.md#第70段階-分散線形代数のリンク境界)のprovider選択テストと実MPIの実数/複素数SVD検査が境界を検証します。
数値検査は`tests/run_cwf_svd_mpi.py --help`に従い、使用するMPI/LP64ライブラリ/コンパイラを指定して実行できます。GPUデバイスは不要です。


`Total_Energy`の原子対索引・スレッド集計・CWF分解用行列は、CPU/CUDA/HIP共通のC++ invocationが所有します。
平坦な借用ビューを補助関数へ渡し、評価終了時にまとめて破棄します。
[第71段階](CPP_CORE_MIGRATION.md#第71段階-total_energyの索引と補助領域の所有)で3大域変数を除去し、両SDK各74単位・384 CTest・4ホスト構成と128組の実計算比較を確認しました。
小さなCWFでも範囲内だけを読み、非磁性CWFの末尾合計を原子別表と一致させています。


核間・中性原子エネルギーのCPU積分、スレッド集計、GPUへ渡す原子対データも共通invocationの所有へ移しました。
[第72段階](CPP_CORE_MIGRATION.md#第72段階-核間中性原子エネルギーの補助領域)では18か所の手動確保を除去しています。
空rankにも有効な借用行を渡し、385 CTest・4ホスト構成・両SDK各74単位と78組の実計算比較を確認しました。

細格子XC補正も点×4の角度行列、成分×ワーカー×近接原子の集計、ワーカーごとの6微分行へ平坦化しました。
既存の格子生成とGPU APIには所有者に属する借用行を渡します。
[第73段階](CPP_CORE_MIGRATION.md#第73段階-細格子xc補正の作業領域)では15か所の手動確保・3つの未使用staticを除去し、
386 CTest・4ホスト構成・両SDK各74単位・84組の収束比較を確認しました。カーネルと機種別の選択方針は維持しています。

DFT-D3の配位数微分も、C++が所有する原子×原子×周期像3軸の連続5次元テンソルへ移行しました。
[第74段階](CPP_CORE_MIGRATION.md#第74段階-dft-d3の5次元作業領域)では最後の10か所の手動確保を除去し、
393 CTest、4ホスト構成、両SDK各74単位と64組の収束比較を確認しました。
所有コアにMPI/device runtimeを導入せず、両GPUの数値実装・機種別選択を保っています。

`-runtest`系でも各計算のDFT-D2/D3初期化を行うようにしました。
[第75段階](CPP_CORE_MIGRATION.md#第75段階-連続テスト経路の分散補正初期化)ではCPU/GPUと`-runtest`/`-runtestL`を組み合わせた
専用入力80計算を通常実行と比較し、実SDK両方の各74単位を検証しています。通常main・共有コア・GPUカーネルは同一です。

応力計算も呼び出し単位のC++所有へ移し、9か所のスレッド集計とHartreeのFFT行を平坦なビューで再利用します。
[第76段階](CPP_CORE_MIGRATION.md#第76段階-応力計算の呼び出し領域とスレッド集計)で20か所の手動確保・1つの未使用staticを除去し、
394 CTest・4ホスト構成・両SDK各74単位・48組の応力付き実計算を検証しました。共有コアとGPUカーネルは同一です。

エネルギー・応力の角度格子はC++の連続2次元領域を共有の実装で所有し、StressのXC作業領域も平坦なビューへ移しました。
[第77段階](CPP_CORE_MIGRATION.md#第77段階-エネルギーと応力の角度格子所有xc作業領域の共通化)で15か所の手動確保を除去し、
401 CTest・4ホスト構成・両SDK各74単位・54組の応力付き実計算を検証しました。共有コアは更新し、既存GPUカーネルを維持しています。

`Stress3`のポテンシャル・軌道微分・GGA勾配は呼び出し所有の連続ビューへ移し、22か所の手動確保と軌道サンプラーの手動破棄を除去しました。
[第78段階](CPP_CORE_MIGRATION.md)で402 CTest・4ホスト構成・両SDK各74単位・60組の応力付き実計算・4組の非コリニア通常計算を検証しました。
共有コアと既存のGPUカーネルを維持しています。

ForceとStressのhalo密度所有を共有し、運動エネルギーの複素行列も平坦なビューへ移しました。27か所の手動確保とFNAN[0]の4書き込みを除きました。
[第79段階](CPP_CORE_MIGRATION.md)で404 CTest・4ホスト構成・両SDK各74単位・60組の応力付き実計算・4組の非コリニア通常計算を検証しました。
共有コアと既存のGPUカーネルを維持しています。

VNA応力のprivate導関数の出力と作業リストをinvocation所有へ移し、数値ポインタ木と未使用配列を含む27か所の手動確保を除きました。
[第80段階](CPP_CORE_MIGRATION.md)で405 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
共有コア・Forceの数値本体・CUDA/HIPカーネルは同一で、Intel/Appleを含む将来のバックエンドに依存しないホスト所有境界を使います。

非局所応力のprivate導関数と複素作業領域をinvocation所有へ移し、論理5次元を平坦なビューにして51か所の手動確保を除きました。
[第81段階](CPP_CORE_MIGRATION.md)で406 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
共有コア・Forceの数値本体・CUDA/HIPカーネルは同一で、Intel/Appleを含む将来のバックエンドに依存しないホスト所有境界を使います。

原子密度格子・カットオフ積分・重なり行列通信をinvocation所有へ移し、Stress.cの直接のmalloc/freeを6→0か所にしました。
[第82段階](CPP_CORE_MIGRATION.md)で409 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
共有コア・Forceの数値本体・CUDA/HIPカーネルは同一で、Intel/Appleを含む将来のバックエンドに依存しないホスト所有境界を使います。

VNA/非局所応力のプロジェクタ通信ハンドルを既存C++リソース群に所有させ、2つの明示的な破棄呼び出しを除きました。
[第83段階](CPP_CORE_MIGRATION.md)で410 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
共有コア・Forceの数値本体・CUDA/HIPカーネルは同一で、Intel/Appleを含む将来のバックエンドに依存しないホスト所有境界を使います。

Total_EnergyとStressの中性原子の二中心・カットオフ積分を、明示した借用行ビューを使う共通モジュールへ移しました。
[第84段階](CPP_CORE_MIGRATION.md)でC11/C++17、411 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
HIPの共有ソース投影にも登録しています。共有コア・CUDA/HIPカーネルと各GPUの実行方針を保ち、SDKに依存しないホスト境界を使います。

Total_EnergyとStressの中性原子の格子構築を、明示的な積分規則と借用配列を使う共通モジュールへ移しました。
[第85段階](CPP_CORE_MIGRATION.md)でGauss点数2/3・C11/C++17、411 CTest・4ホスト構成・両SDK各74単位・64組の実計算と性能を検証しました。
既存C++軸バッファ・表の所有者を保ち、共有コア・CUDA/HIPカーネルと各GPUの実行方針は同一です。

中性原子の5つの格子領域は計算コンテキスト内のC++/mdspan所有者へ移し、C側は同じセルの互換別名を借用します。
Total_Energy/Stressと両DFTに既存コンテキストを明示し、ネイティブ確保/解放境界をC11/C++17で検査しました。
[第86段階](CPP_CORE_MIGRATION.md)で418 CTest・4ホスト構成・両SDK各76単位・64組の物理比較と性能を確認しています。
共有Coreは変更されています。CUDA/HIPの数値カーネル、GeForce/A100/H100の実行方針は保持しました。

中性原子の5つの大域格子ポインタとCoreの行ポインタ表を削除し、CPU・CUDA・HIPの消費側へ連続ビューを明示しています。
[第87段階](CPP_CORE_MIGRATION.md)で418 CTest・4ホスト構成・両SDK各77単位・64組の物理比較と性能を確認しました。
Total_Energy_GPU.cもSDK対象に追加し、CUDA/HIP転送準備のCPU試験各336ケースを実施しています。
共有Coreは変更されています。GPU数値カーネルと各GPUの容量・同時実行・転送方針は保持しました。

格子点数と格子間隔の数値領域を、計算コンテキストの型付きC++/mdspan所有者へ移しました。C側は既存の1段ポインタを借用します。
[第88段階](CPP_CORE_MIGRATION.md)で425 CTest・4ホスト構成・両SDK各77単位・64組の物理比較と性能を確認しました。
raw AtomSpecies照合と格子本体との寿命独立性、実際の確保/解放境界をC11/C++17で検査しています。
共有Coreは変更されています。CPU/CUDA/HIPの数値消費側と各GPUの実行方針はバイト単位で保持しました。

以下の CTest は、コアを含むビルドの完了後に実行します。コアの GPU テストは実機を使います。

```sh
ctest --test-dir build/cuda --output-on-failure
ctest --test-dir build/hip --output-on-failure
```

CUDA の `vna-archive-recovery` は、VNA 行列の一括計算と容量不足時の復旧を
ASan/UBSan で検証します。FP32/FP64、ハロー、空ランク、メモリ確保・転送の失敗、
ロックと一時配列の解放、CPU 復旧後の数値結果を確認します。
実際の GPU カーネルを使う同じ試験は次のように実行できます。

```sh
OPENMX_TEST_GPU=1 CC=nvc python3 tests/run_setpro_archived_cpu.py
```

多数の MPI ランクで大きなセルを計算すると、VNA の全ランク分の配列が GPU に
同時には収まらないことがあります。CUDA 版はその場合、GPU の使用をランク間で
調整し、各ランクの配列を一度だけ転送して一括計算します。単一ランク分も収まらない
場合は、分割計算に進みます。`OPENMX_SETPRO_VERBOSE=1` を設定すると、
`HVNA archived GPU batch` を含む各段階の進行状況を標準エラーへ出力します。

2026-10-19 に RTX 5080、NVHPC 26.9 / CUDA 13.4 で、216 原子の Si
（Si7.0-s2p2d1 / Si_PBE19、200 Ry、非共線 Cluster）を検証しました。
18 MPI × 1 スレッド、MPS 有効の GPU 計算と `OPENMX_GPU=0` の CPU 計算は、
いずれも入力の全 25 SCF 反復と力の計算を正常終了しました。CPU/GPU の差は
全エネルギー `2.13e-10 Ha`、力の最大成分差 `1.28e-10 Ha/bohr` で、
両者とも許容誤差 `1e-7` 内です。CTest 全 35 件と、上記の GPU カーネル試験も合格しました。
入力、実行ログ、全エネルギー成分・648 成分の力の照合結果は
`build/sidia333-freeze/validation.json` と同ディレクトリに保存しています。

共通テストはソースの選択、取り込み時のチェックサム、CUDA ヘッダーと HIP 互換
ヘッダーの分離、依存物の独立性、CUDA・HIP の CMake ターゲットのコンパイル指定を検証します。
共通化後は、両バックエンドが同じ実体を参照すること、置換元の重複が残らないこと、
既存ビルドのリンク更新も検証します。
HIP の CTest はさらに MI300A/Radeon の演算方針、非共線バンドの復旧処理、
MPI ランク起動処理をホスト上で検証します。AMD GPU を使用する実機試験とは別です。
AMD 版から取り込んだ追加テストは `build/hip/native/tests/` から実行できます。

共通 GPU 処理のホスト試験は、GPU API を模擬して数値結果、メモリ境界、
割り当て失敗時の巻き戻し、デバイスとスコープの復元を検証します。
CUDA には `tests/`、HIP には準備済みの `build/hip/native/tests/` を指定します。
実機のストリーム、P2P 転送、GPU コンパイラによるオフロードの検証は別途必要です。

```sh
# ASan を使う試験ではスタックサイズを unlimited にしないでください。
ulimit -s 8192
for backend_tests in tests build/hip/native/tests; do
  for test in gpu_vector gpu_task gpu_bilinear gpu_workers gpu_dense_workers \
              mgpu_gemm mgpu_runtime mgpu_band_plan mgpu_band_group magma_mgpu \
              dm_capacity grid_recovery energy_capacity hamiltonian_capacity \
              projector_recovery setpro_capacity density_capacity; do
    python3 "$backend_tests/run_${test}_cpu.py" || exit 1
  done
done
```

2026-10-18 の共通化では、RTX 5080 環境で CUDA 本体をビルドし、4 MPI × 1 スレッドの
CPU／CUDA `-runtest` 全 14 件を、変更前の実行ファイルと付属参照値の両方に対して
検証しました。変更前との差は CPU 経路で出力精度内のゼロ、CUDA 経路で最大
`7e-12 Ha`（エネルギー）、`2e-12 Ha/bohr`（力）です。
両バックエンドの上記ホスト試験、メモリ・容量判定・ELPA/COSMA の MPI 試験、
CPU ELPA 接続試験も合格しています。HIP 向け共通 C ソース 38 件は OpenMP を有効にした
ホスト構文検査を行いました。この環境には ROCm と AMD GPU がないため、今回の変更の
HIP デバイスコンパイルと AMD 実機検証は未実施です。

CPU の ELPA 接続部は、実際の MPI と LAPACK を使って検証できます。
次の試験は実数・複素数、一段階法・二段階法、部分固有ベクトル、長方形のプロセス
グリッド、MPI 部分コミュニケータ、空のローカル行・列を確認します。
HIP ビルドでは `--build-dir build/hip` を指定します。

```sh
python3 tests/run_elpa_cpu_mpi.py --build-dir build/cuda
```

標準の CPU 回帰試験は、既存の入力と参照値を読み取り、別のディレクトリに結果を
保存して実行します。各出力先には未使用のディレクトリを指定してください。
`--reference` は全エネルギーに加え、各原子の力の全成分を参照値と比較します。

```sh
python3 tools/run_gpu_suites.py --binary build/cuda/openmx \
  --output build/cpu-elpa-runtest --suite S --ranks 18 --threads 1 \
  --env OPENMX_GPU=0 --together
python3 tools/compare_gpu_suites.py --reference build/cpu-elpa-runtest

python3 tools/run_gpu_suites.py --binary build/cuda/openmx \
  --output build/cpu-elpa-runtestL --suite L --ranks 18 --threads 1 \
  --env OPENMX_GPU=0 --together
python3 tools/compare_gpu_suites.py --reference build/cpu-elpa-runtestL
```
