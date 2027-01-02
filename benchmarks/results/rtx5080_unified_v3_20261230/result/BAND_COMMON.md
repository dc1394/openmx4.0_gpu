# 共通する反復区間での変換時間

詳細計測版で第2〜25反復を対象とし、両方が通常計算の回だけを使う。初回・FP64確認・力を含む総時間は別に扱う。各列は2担当の処理区間の和集合を反復ごとに求めたもの。順・逆を併せた値でも重なりを除く。計測用の同期があるため、全体を何倍高速化したかの判定には用いない。

「回数一致」は順変換・逆変換・補正更新・FP32求解・FP64代行の実行回数が一致した反復数。S1では省略した積や求解により回数が変わり得る。「倍率」はこの共通区間の変換時間合計の比。初回、API別の時間、求解回数が初めて異なる反復は [集計CSV](band-common.csv) に記録。

## Si216B

|対照|変更|回数一致|順 対照 ms|順 変更 ms|逆 対照 ms|逆 変更 ms|両変換 対照 ms|両変換 変更 ms|倍率|短縮回|E/F 対照比|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|off3-auto|rect-auto|21/21|41.38|41.52|22.70|7.43|64.08|48.95|1.309|21|通過|
|off3-auto|seq-auto|21/21|41.38|29.32|22.70|17.72|64.08|47.03|1.362|21|通過|
|off3-auto|joint-auto|21/21|41.38|29.72|22.70|7.07|64.08|36.79|1.742|21|通過|
|onesimple-auto|oneorder-auto|21/21|91.44|91.48|23.48|23.45|114.91|114.94|1.000|9|通過|
|onesimple-auto|oneholdX-auto|21/21|91.44|90.96|23.48|23.47|114.91|114.43|1.004|12|通過|
|onesimple-auto|oneholdQ-auto|21/21|91.44|91.40|23.48|23.32|114.91|114.72|1.002|11|通過|
|onesimple-auto|oneholdA-auto|0/21|91.44|68.17|23.48|23.40|114.91|91.57|1.255|21|通過|
|oneorder-auto|oneholdX-auto|21/21|91.48|90.96|23.45|23.47|114.94|114.43|1.004|14|通過|
|oneholdX-auto|oneholdQ-auto|21/21|90.96|91.40|23.47|23.32|114.43|114.72|0.997|7|通過|
|oneholdQ-auto|oneholdA-auto|0/21|91.40|68.17|23.32|23.40|114.72|91.57|1.253|21|通過|
|freesimple-auto|freeorder-auto|21/21|42.13|41.21|22.26|22.31|64.39|63.52|1.014|13|通過|
|freesimple-auto|freeholdA-auto|21/21|42.13|41.29|22.26|22.65|64.39|63.95|1.007|11|通過|
|simplelimit-auto|simpleowners-auto|21/21|87.76|90.87|22.34|23.23|110.10|114.10|0.965|0|通過|
|simpleowners-auto|simplecopies-auto|21/21|90.87|109.12|23.23|23.35|114.10|132.47|0.861|0|通過|
|simplecopies-auto|simplenowarm-auto|9/21|109.12|106.02|23.35|23.10|132.47|129.12|1.026|21|通過|
|simplecopies-auto|simpleperiodic-auto|16/21|109.12|106.09|23.35|22.50|132.47|128.59|1.030|21|通過|
|holdAlimit-auto|holdAowners-auto|21/21|68.14|67.79|23.23|23.15|91.37|90.93|1.005|12|通過|
|holdAowners-auto|holdAcopies-auto|21/21|67.79|76.90|23.15|23.31|90.93|100.22|0.907|0|通過|
|holdAcopies-auto|holdAnowarm-auto|9/21|76.90|74.90|23.31|22.78|100.22|97.68|1.026|21|通過|
|holdAcopies-auto|holdAperiodic-auto|16/21|76.90|75.29|23.31|22.39|100.22|97.68|1.026|21|通過|
|queuedSimpleowners-auto|queuedSimplecopies-auto|21/21|90.41|108.60|23.27|23.36|113.68|131.95|0.862|0|通過|
|queuedHoldAowners-auto|queuedHoldAcopies-auto|21/21|67.86|77.03|23.41|23.15|91.27|100.17|0.911|0|通過|
|queuedReuseRect-auto|queuedReuseRectFull-auto|21/21|41.01|28.67|7.11|6.86|48.12|35.53|1.354|21|通過|
|queuedReuseRect-auto|queuedReuseRectBudget-auto|21/21|41.01|41.12|7.11|6.99|48.12|48.11|1.000|9|通過|
|queuedReuseRect-auto|queuedReuseRectCopy-auto|21/21|41.01|40.98|7.11|7.42|48.12|48.40|0.994|10|通過|
|queuedReuseRectBudget-auto|queuedReuseRectCopy-auto|21/21|41.12|40.98|6.99|7.42|48.11|48.40|0.994|8|通過|
|queuedReuseRectFull-auto|queuedReuseRectFullBudget-auto|21/21|28.67|28.96|6.86|6.81|35.53|35.78|0.993|8|通過|
|queuedReuseRectFull-auto|queuedReuseRectFullCopy-auto|21/21|28.67|28.76|6.86|7.00|35.53|35.76|0.994|8|通過|
|queuedReuseRectFullBudget-auto|queuedReuseRectFullCopy-auto|21/21|28.96|28.76|6.81|7.00|35.78|35.76|1.000|12|通過|
|off3-FP|rect-FP|21/21|895.45|896.23|439.49|94.70|1334.95|990.93|1.347|21|通過|



## Si384B

|対照|変更|回数一致|順 対照 ms|順 変更 ms|逆 対照 ms|逆 変更 ms|両変換 対照 ms|両変換 変更 ms|倍率|短縮回|E/F 対照比|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|off3-auto|rect-auto|22/22|239.04|237.44|120.23|36.04|359.28|273.48|1.314|22|通過|
|off3-auto|seq-auto|22/22|239.04|238.05|120.23|118.70|359.28|356.75|1.007|12|通過|
|off3-auto|joint-auto|22/22|239.04|238.01|120.23|24.34|359.28|262.35|1.369|22|通過|
|onesimple-auto|oneorder-auto|22/22|514.84|515.77|126.62|126.32|641.46|642.10|0.999|10|通過|
|onesimple-auto|oneholdX-auto|22/22|514.84|513.46|126.62|126.71|641.46|640.16|1.002|16|通過|
|onesimple-auto|oneholdQ-auto|0/22|514.84|513.07|126.62|127.77|641.46|640.84|1.001|11|通過|
|onesimple-auto|oneholdA-auto|0/22|514.84|386.24|126.62|126.12|641.46|512.36|1.252|22|通過|
|oneorder-auto|oneholdX-auto|22/22|515.77|513.46|126.32|126.71|642.10|640.16|1.003|17|通過|
|oneholdX-auto|oneholdQ-auto|0/22|513.46|513.07|126.71|127.77|640.16|640.84|0.999|9|通過|
|oneholdQ-auto|oneholdA-auto|0/22|513.07|386.24|127.77|126.12|640.84|512.36|1.251|22|通過|
|freesimple-auto|freeorder-auto|22/22|236.55|233.28|121.08|119.15|357.63|352.43|1.015|17|通過|
|freesimple-auto|freeholdA-auto|22/22|236.55|233.77|121.08|117.32|357.63|351.09|1.019|20|通過|
|simplelimit-auto|simpleowners-auto|0/22|492.19|513.31|125.44|128.62|617.63|641.94|0.962|0|通過|
|simpleowners-auto|simplecopies-auto|22/22|513.31|571.41|128.62|128.77|641.94|700.18|0.917|0|通過|
|holdAlimit-auto|holdAowners-auto|0/22|384.83|385.45|125.42|127.85|510.25|513.30|0.994|0|通過|
|holdAowners-auto|holdAcopies-auto|22/22|385.45|414.62|127.85|127.93|513.30|542.55|0.946|0|通過|
|queuedSimpleowners-auto|queuedSimplecopies-auto|22/22|513.39|570.98|128.37|128.90|641.76|699.88|0.917|0|通過|
|queuedHoldAowners-auto|queuedHoldAcopies-auto|22/22|385.39|414.18|127.82|127.99|513.21|542.17|0.947|0|通過|
|queuedReuseRect-auto|queuedReuseRectFull-auto|22/22|235.68|235.00|36.75|23.96|272.43|258.96|1.052|20|通過|
|queuedReuseRect-auto|queuedReuseRectBudget-auto|22/22|235.68|238.00|36.75|36.22|272.43|274.22|0.993|10|通過|
|queuedReuseRect-auto|queuedReuseRectCopy-auto|22/22|235.68|235.54|36.75|34.59|272.43|270.13|1.009|15|通過|
|queuedReuseRectBudget-auto|queuedReuseRectCopy-auto|22/22|238.00|235.54|36.22|34.59|274.22|270.13|1.015|14|通過|
|queuedReuseRectFull-auto|queuedReuseRectFullBudget-auto|22/22|235.00|236.41|23.96|24.58|258.96|260.99|0.992|6|通過|
|queuedReuseRectFull-auto|queuedReuseRectFullCopy-auto|22/22|235.00|234.82|23.96|23.68|258.96|258.50|1.002|7|通過|
|queuedReuseRectFullBudget-auto|queuedReuseRectFullCopy-auto|22/22|236.41|234.82|24.58|23.68|260.99|258.50|1.010|13|通過|
|off3-FP|rect-FP|22/22|4876.19|4865.99|2437.24|542.39|7313.44|5408.38|1.352|22|通過|



## DNA650

|対照|変更|回数一致|順 対照 ms|順 変更 ms|逆 対照 ms|逆 変更 ms|両変換 対照 ms|両変換 変更 ms|倍率|短縮回|E/F 対照比|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|off3-auto|rect-auto|24/24|1226.27|1227.00|298.96|79.47|1525.23|1306.48|1.167|24|通過|
|off3-auto|seq-auto|24/24|1226.27|587.13|298.96|159.25|1525.23|746.38|2.044|24|通過|
|off3-auto|joint-auto|24/24|1226.27|590.54|298.96|47.79|1525.23|638.33|2.389|24|通過|
|onesimple-auto|oneorder-auto|24/24|1226.05|1225.56|298.40|298.54|1524.44|1524.10|1.000|11|通過|
|onesimple-auto|oneholdX-auto|24/24|1226.05|1222.19|298.40|298.05|1524.44|1520.25|1.003|23|通過|
|onesimple-auto|oneholdQ-auto|0/24|1226.05|1223.46|298.40|298.76|1524.44|1522.22|1.001|17|通過|
|onesimple-auto|oneholdA-auto|0/24|1226.05|918.61|298.40|298.69|1524.44|1217.30|1.252|24|通過|
|oneorder-auto|oneholdX-auto|24/24|1225.56|1222.19|298.54|298.05|1524.10|1520.25|1.003|23|通過|
|oneholdX-auto|oneholdQ-auto|0/24|1222.19|1223.46|298.05|298.76|1520.25|1522.22|0.999|10|通過|
|oneholdQ-auto|oneholdA-auto|0/24|1223.46|918.61|298.76|298.69|1522.22|1217.30|1.250|24|通過|
|freesimple-auto|freeorder-auto|24/24|1223.06|1218.73|297.94|297.41|1521.00|1516.14|1.003|24|通過|
|freesimple-auto|freeholdA-auto|0/24|1223.06|915.41|297.94|297.43|1521.00|1212.84|1.254|24|通過|
|simplelimit-auto|simpleowners-auto|0/24|1204.61|1219.36|297.23|296.61|1501.84|1515.97|0.991|12|通過|
|simpleowners-auto|simplecopies-auto|24/24|1219.36|1320.65|296.61|297.20|1515.97|1617.84|0.937|0|通過|
|holdAlimit-auto|holdAowners-auto|0/24|915.30|914.80|296.97|297.48|1212.27|1212.28|1.000|13|通過|
|holdAowners-auto|holdAcopies-auto|22/24|914.80|965.97|297.48|297.20|1212.28|1263.16|0.960|0|通過|
