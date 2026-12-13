# 2026年12月13日 コードレビューへの対応

対象は `main` の `0a340abb`。項目番号は同日付のレビュー報告書に従う。
数値試験では、固定回数での経路比較とSCF収束を確認する試験を分けた。

## 数値と並列実行の検証

| 計算 | 条件 | 結果 |
| --- | --- | --- |
| H₂O | 同梱入力、2 MPI、2ステップのSCF収束と最終力を同梱出力と比較 | CPUとCUDAの各経路で、エネルギー差は最大 4.264×10⁻⁸ Ha、力の成分差は最大 8.219×10⁻⁹ Ha/bohr |
| Ndia2、GaAs、Cr2 | 各2 MPI、CPUとCUDAを比較 | 総エネルギー差は最大 1.202×10⁻¹¹ Ha、力の成分差は最大 1.54×10⁻¹⁰ Ha/bohr |
| Si 2原子、HSE06 | 4 MPI、CPU 1・2スレッド、CUDA 1スレッド。共通の4条件を比較 | 総エネルギー差は最大 2×10⁻¹² Ha、力の成分差は最大 1×10⁻¹² Ha/bohr。交換エネルギーは出力桁で一致 |
| Si 8原子、非共線DC-LNO | `Si7.0-s1p1`、2 MPI、各1スレッド、別々のCPU版とCUDA版 | 総エネルギー差 2.4×10⁻¹¹ Ha、力の成分差は最大 2.8×10⁻¹¹ Ha/bohr、NormRDの差は最大 4×10⁻¹² |
| 同じDC-LNO入力 | CUDA版の `elpa2` と `gpusolver`、2 MPI、各1スレッド | 総エネルギー差 2.2×10⁻¹¹ Ha、力の成分差は最大 2.8×10⁻¹¹ Ha/bohr |
| Si 8原子、非共線DC-LNO | `Si7.0-s2p2d1`、`orderN.HoppingRanges` 3.0 と 8.0、CPU 8 MPI×2スレッド、CUDA 2 MPI×1スレッド | 総エネルギー差は最大 1.313×10⁻⁹ Ha、力の成分差は最大 1.81×10⁻¹⁰ Ha/bohr |

DC-LNOでは各サイトのスピン方位を変え、`scf.fp32.enable off`、100 Ry、SCF 3回で比較した。
この条件では未収束であり、上表の値は同じ計算段階での経路差を示す。
大きい基底ではCPU 2 MPI×1スレッドの試験が制限時間に達したため、表に示した並列度で再実行した。
Ndia2、GaAs、Cr2の同梱出力に対する差は、経路間の差より大きい。最大はエネルギーで
1.051×10⁻⁵ Ha（GaAs）、力の成分で 7.830×10⁻⁸ Ha/bohr（Cr2）だった。

CPU版にはGCC、Open MPI、MKLを使用した。CUDA版はNVIDIA HPC SDK 26.9、CUDA 13.4、
GeForce RTX 5080 1枚で実行した。次の例では未使用の出力ディレクトリを指定する。

```sh
python3 tests/run_scf_water.py build/cpu/openmx --ranks 2 --check-invalid
python3 tests/run_scf_water.py build/cuda/openmx --solver gpusolver --ranks 2 --check-invalid
python3 tests/run_dclno_noncol_scf.py --cpu build/cpu/openmx --gpu build/cuda/openmx --output build/check-nc
python3 tests/run_exx_logging.py --binary build/cpu/openmx --backend cpu --threads 2 --output build/check-exx-cpu
python3 tests/run_exx_logging.py --binary build/cuda/openmx --backend cuda --output build/check-exx-cuda
```

## 指摘と変更箇所

| 項目 | 主な変更 |
| --- | --- |
| CRIT-01、HIGH-11〜13 | 非共線DC-LNOの逆変換で第2行列に共役転置を適用。固有対の個数と有限性を検査し、不正な結果を公開する前にCPUへ戻す。Bandの基底と容量の再利用条件、精密化の位相変換、補正中の演算精度切り替えの検知を修正 |
| CRIT-02〜05、HIGH-06〜08 | Zeeman・XMCD項とGPUの適用条件を修正。Cluster以外での誤った精密化を防止。コアホール力を正しい軸へ加算。スピン分極の下限を対称化し、HIPのPBE計算を共通化。応力計算とVNAの次数上限、HIPの常駐配列の検査を修正 |
| CRIT-06、11、HIGH-15 | MAGMAの単精度ワークサイズ照会を上方向に丸め、整数範囲とバイト数を検査。CUDAの共有メモリーを整列。行列の積と転置時の先頭次元を修正 |
| CRIT-07〜10、HIGH-02、04、05、09、22、MED-02 | 回復対象のメモリー不足だけを消費。密度転送と同期の成否を検査。ワーカーのデバイス設定と復元、Krylovの共有フラグ、キャッシュの解放時期を修正。UUIDとPCI情報で物理GPUの共有数を集計。プローブ用ロックの所有者、リンク、待ち時間を検査 |
| CRIT-12、HIGH-16〜18、MED-08 | 動径表、球ベッセル関数、ABF、遮蔽交換、SIMDの境界と極限値を修正。Cインターフェースでの例外流出、所有者の競合、グリッド分割の失敗時に残る完了待ちを修正 |
| CRIT-13、15、HIGH-14、MED-11 | LNBO、LNAO、バンド展開と状態密度の配列の解放時期を修正。再確保時に旧サイズを使用。輸送計算の共有定義を一か所に集約し `-fcommon` を撤廃。Wannier射影の回転処理を修正 |
| CRIT-14、15、HIGH-10、19〜21、MED-10 | 数値と文字列の範囲、入力の分岐、再起動ファイルの形式を検査。入力成功を全ランクで確認してからGPUの通信グループを作成。環境設定の共有とCLI・外部APIの初期化を統一。MPIは呼び出し側が所有。C・Fortran・CPU用Pythonのビルドを追加 |
| HIGH-01、MED-01、03〜06 | HIPの内側ループの並列化、デバイス上の行列と作業表の再利用、GEMMul8の見積りと複数GPU経路を修正。CUDAの積を実行するストリームで同期し、転送用の領域を再利用。DF演算のFMA縮約、原点での力、DOS・バンド経路の失敗処理を修正 |
| HIGH-03、MED-07 | EXXの作業領域を単一の連続領域に集約し、見積りと配置を統一。GPU許可と下限を伝播。Anderson外挿は小分けのHouseholder QRに変更し、係数の絶対値の和が32を超えると古い履歴から外す。Bloch位相を再利用し、同一原子対の和の順序を保って並列化 |
| MED-09、12、Low | Band・Clusterのキャッシュ解放と共有制御を統合し、シグネチャが異なる補助関数を区別。CPUスタブ、ネイティブビルド、HIPテストの再生成、CUDA・HIPの大域状態監査、Dockerのビルド元と実行時ファイルを修正。旧バックアップと不要な処理を除去 |

## 検証範囲と制限

- CPU版は `OPENMX_BUILD_API=ON` と `OPENMX_BUILD_PYTHON_API=ON` でCTest 642件が通過した。
  Ubuntu 24.04のOpenBLAS構成でもGCC 13とClang 18で各22件が通過した。
- APIでは、1ランクだけ不正な入力を与える試験、3 MPIのうち2ランクでの水分子の計算、
  3ランクへの再起動データの再分割と読み込み、mpi4pyからの同一プロセスでの連続2回の計算を確認した。
  HKSの正常な書き出しと、出力先が存在しない場合の全ランクの異常終了も確認した。
- CUDAの125翻訳単位と、ROCm 7.2の `gfx942`・`gfx1200` 各127翻訳単位をコンパイルした。
  [大域状態の監査](GLOBAL_STATE_AUDIT.md) ではCUDA 296件、HIP 295件のC翻訳単位を解析した。
  非Cファイルには識別子の追加検査を行う。
- AMD実機、複数の物理GPU、複数ノードでの動作と性能は未確認。障害注入や模擬デバイスの試験を含む。
  Dockerはビルド入力と実行時ファイルの選別を検査した。公開用イメージの全ビルドとGitHub Actionsでの実行は未確認。
- 異なるストリームから入力されるCUDA精密化の入口では全体同期を維持した。GEMMul8の32 MiB固定予約、
  FP8への切り替え、対称・エルミート行列用の別演算は、対象GPUで精度とメモリー使用量を検証してから判断する。
  ドライバーにはデバイス固有の条件コンパイルが残る。
