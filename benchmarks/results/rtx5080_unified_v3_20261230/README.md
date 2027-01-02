# OpenMX 4.0 GPU 統合研究計画 v3　RTX 5080 測定記録

[詳細報告書](REPORT_ja.md) ・ [図表付きPDF（10ページ）](REPORT_ja.pdf) ・ [採用候補](result/MAIN_CANDIDATES.md) ・ [実施範囲と保留項目](result/V3_STATUS.md)

2026年12月30日から2027年1月1日までの計測。基準版は main の 9c2c9b0b。主計時では GeForce RTX 5080 1台、MPS、18 MPI × 2 OpenMP、BLAS 1スレッドを使用した。全516本のSCFのうち511本が上限前に収束した。反復上限の5本も収録し、SCF開始前の入力エラー1件と区別した。

## 計時と精度

各系列・入力でAとBを各1回予熱した後、交互に先行方式を切り替えて各10組を測った。各試行の全計算時間には力を含めた。短縮率は各組で求めた 100 × (1 - B/A) の中央値。

|比較|測った版と条件|主な結果|
|---|---|---|
|N|main と bands。ネイティブFP64で必要な行だけを逆変換（S2）|Si384で10.83%、Si216で6.07%短縮。20組全てSCF回数が一致|
|M|main と bands。既定精度でS2と分割削減を併用|Si384で1.69%、Si216で0.76%短縮。Si384の速度比目標1.02倍には未達|
|F|同じ fast バイナリーで通常反復の順変換を15 accurateと12 fastで比較|Si384で1.11%短縮。10組中1組でSCFが1回増加|

- [8系列の集計](result/timing_comparison.csv) ・ [全80組](result/timing_80_pairs.csv) ・ [停止回の変化](result/PAIR_CHECKS.md) ・ [固有値計算の内訳](result/BAND_TIMES.md)
- [全起動](data/runs.csv) ・ [系別件数](result/systems_overview.csv) ・ [終了状態](result/termination.csv) ・ [DNA650を速度評価から外した理由](result/SCOPE.md)
- [原本での密度行列の検算](result/PAIRED_DENSITY.md) ・ [実空間](result/GRID.md) ・ [金属](result/METALS.md) ・ [順変換の模型](result/MODEL.md)

## 計測時のソースと実行ファイル

[versions.csv](versions.csv) は各段階のコミットとツリー、実行ファイルのSHA-256、起動数を対応づける。通常版の差分を計測時に保存した版とバイト単位で照合した。診断版のコミット欄は計測コードを追加する前のソースを示す。補助的な計測用コピーや外部ライブラリーの変更は実装に含めていない。

|段階|変更|
|---|---|
|common2|補正結果を検査してから出力を確定|
|rect|[S2単独の変更](https://github.com/dc1394/openmx4.0_gpu/commit/b583aaec5f3edf2063683ed15a8c8fc728a59c50)。単独移植用に分離した段階で、ここだけでビルドした計時はない|
|bands|S2と、GPUの同時担当数と予約容量を保つ分割削減。NはS2だけを有効にし、Mは両方を有効にした|
|passes / basis / queued / guarded|第2パスの再利用、基底転送、作業領域の事前確保、初期化失敗時の復帰|
|realgrid|格子計算の二重バッファーとPoisson・局所PBEの並行実行|
|fast|対象となる順変換だけでGEMMul8の法の数を指定|

[設定一覧](../../../docs/ENVIRONMENT_VARIABLES.md) ・ [段階別の検査記録](result/PORT.md) ・ [再確認したホストとCUDAのテスト](validation.txt)

## 保存データの再集計

このディレクトリで次のコマンドを実行する。Python 3.9以降の標準ライブラリーを使用し、GPU・MPI・外部ファイルは不要。

~~~sh
python3 verify.py
~~~

[検証スクリプト](verify.py)は[収録ファイルのSHA-256](SHA256SUMS)、57種類の入力、17,515回の反復、原子別158,209件、全80組の時間とエネルギー・力の差、予熱と対照374件を照合する。密度行列は保存された比較値を確認する。行列そのものからの再計算には再開ファイルの原本が必要。

- [80組の表](result/timing_80_pairs.csv)のA、Bは[試行一覧](data/runs.csv)のrun_id。同じIDを反復・原子・時間の表で参照できる。各系列の個別表では i=0 が予熱。実行順と切替は freeze/ の各系列のJSONを参照。
- data/inputs/ の入力と大きな表はgzip形式。入力ハッシュは展開後のバイト列を対象にしている。座標はÅ、全エネルギーはHa、力はHa/bohr、磁化はμB。Tcalc_s は全ランク最大全計算秒、Tjob_s はMPI起動を含むジョブ秒。
- [診断表の索引](diagnostics/index.csv)に188本の反復、精度、残差、行列形状の記録をまとめた。shapes.csv.gz は562,323件の行列積を実行と形状・設定ごとに集計している。詳細計測には同期の費用が含まれる。
- PDFは別途作成した測定データZIPの原版。最終ページの収録先はZIP内の構成を指す。Git版では[Markdown報告書](REPORT_ja.md)のリンクを参照。個別の行列積ログや再開データ、実行ファイルは省いた。evidence/ は失敗と復帰に関係するログの抜粋、context/ は今回の主計時と分けた前段の記録。

測定データZIPのSHA-256は `be72fa5cde574c9e76f92dd3f94c986ddd910e057b5a1b5ca7a20e23296608ab`。
