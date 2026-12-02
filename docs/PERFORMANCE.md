# 処理速度の測定（2026-12-01）

追加の候補調査は[2026-12-02の性能調査](PERFORMANCE_REVIEW_2026-12-02.md)を参照してください。

## 出力縮小のGPU化（2026-12-02）

モデル倍率より小さい `override_upscale_scale` で、整数分の1に縮小する場合
（例: realesr-animevideov3の4倍出力 → 2倍）、縮小をCPUへ転送する前にGPUで行います
（`TorchUtils.tensor_to_frame(downscale=k)`、`Frame.get_resized_frame_bytes`）。
画素量子化後にk×k平均を取り、OpenCV INTER_AREAと同じ丸め
（2倍は四捨五入、それ以外は偶数丸め）にしています。整数倍以外はCPU縮小のままです。

- 実設定（DRUNet → RIFE 4.26×3 → realesr-animevideov3、2倍出力、TensorRT fp16、
  Linux / RTX 3060 Ti、合成1980×1080・120入力フレーム、エンコードなし）で、
  レンダー時間の中央値は66.14秒 → 60.50秒（−8.5%、1.09倍）。
- 変更前後で88出力フレームのハッシュが完全一致。SDR/HDR・2/3/4倍のCPU INTER_AREAとの一致をテストで確認。
- libsvtav1 preset 4のエンコード込みでも正常終了し、エンコード待ちは発生していません。
- HDRの量子化はfloat32で行います。従来はFP16で65535倍していたため、白付近が `inf` になり
  （CPUでは0、CUDAでは飽和）、32768以上は32刻みでした。SDRの出力は従来と同一です。
- 残りの時間はほぼモデル本体です（DRUNet 177ms、realesr 83ms×3／入力1フレーム）。
  これらはGPUの演算性能の上限近くで動いており、画質を変えずに大きく短縮する余地は小さいです。

フレーム変換、モデル呼び出し、補間、シーン検出、FFmpeg入出力、CLI設定経路を確認し、
画質設定を変えずに毎フレームのデータ移動を削減しました。

## 変更

- シーン検出用の正規化テンソルはGPU上でfloat32演算・8bit量子化してからCPUへ転送。
  従来と同じ丸め順序を保ち、FP16の全画面CPU変換を省略します。
- 拡大モデルラッパーの重複cloneを削除。Frameに保存するときのコピーは維持し、
  再利用されるモデル出力バッファから独立したフレームを保持します。
- Frame.cloneは有効な表現を一度だけコピー。キャッシュ済み表現ごとの上書きも防ぎます。
- 出力リサイズの画素深度判定はバッファ長を参照。サイズ確認だけの全画面コピーを削除。
- AnimeSRの毎フレームのCUDAキャッシュ解放を削除。モデルのロード・アンロード時の解放は維持。
  このモデルの実推論速度は今回未測定です。

モデル、精度、リサイズ方式、エンコーダー設定は変更していません。
ストリーム間の同期と入力テンソルの保護コピーは維持しています。

## 実測

Windows / RTX 4070 Ti 12GB / PyTorch 2.7.0+cu126 / TensorRT 10.9.0.34。
別のPythonプロセスがGPUを使用中でした。専有環境の測定ではありません。

合成動画 `testsrc2`、1920×1080、24fps、24入力フレーム。
DRUNet → RIFE 4.26の3倍補間 → AnimeJaNai V3 Sharp1の2倍拡大。
TensorRT、float16、最適化レベル5、既存エンジンを使用。
シーン検出はCLI既定のpyscenedetect。FFmpeg null出力でエンコードを除外しています。
設定ファイルの入力フォルダが存在せず、指定のrealesr-animevideov3の重みも未保存だったため、
実動画ではなく保存済みの上記モデルで検証しました。

| 処理時間（モデル準備を除く） | 変更前 | 変更後 |
| --- | ---: | ---: |
| 1回目 | 17.90秒 | 17.22秒 |
| 2回目 | 18.26秒 | 17.49秒 |
| 3回目 | 18.33秒 | 17.28秒 |
| 中央値 | 18.26秒 | 17.28秒 |

中央値で **5.4%の時間短縮、約1.057倍の処理速度**。
起動・モデル準備を含む中央値は25.65秒 → 25.41秒です。
短い動画での結果であり、長時間運転やAV1エンコードを含む実処理の短縮率を保証するものではありません。
特に現在の設定のlibsvtav1/preset 4の負荷は、この測定に含みません。

処理別測定（ウォームアップ後20回、前後の測定順を交互に変更、中央値）:

| 処理 | 変更前 | 変更後 |
| --- | ---: | ---: |
| 1080p シーン検出用RGB8への変換・転送 | 30.92ms | 1.54ms |
| 4K シーン検出用RGB8への変換・転送 | 147.84ms | 8.59ms |
| 1080p→半分へのCPUリサイズ | 2.02ms | 0.83ms |
| 4K→半分へのCPUリサイズ | 7.21ms | 2.35ms |

シーン検出の表は画像変換部分のみで、検出アルゴリズムの実行時間を含みません。
リサイズの改善は、モデル本来の倍率と最終出力倍率が異なる場合などに適用されます。

## 正しさの確認

- 同じ合成動画を前後でFFmpeg framemd5へ出力し、全70出力フレームのハッシュが完全一致。
  初回フレームには補間対象の前フレームがないため、24×3−2=70フレームです。
- FP16/FP32、CPU/CUDA、SDR/HDRのシーン検出用変換が従来のNumPy計算と完全一致。
- uint8/uint16のリサイズ、Frameコピーの独立性を確認。
- `python -m unittest discover -s tests -v`: 32件成功。
- NCNN・DirectML・MPS・XPUと、数日間の連続運転は実機検証していません。

## 再測定

測定用動画と結果はGit対象外の `.benchmarks/` に保存します。
GPUが他の処理に使われていない状態で、同じ短い入力区間を使って比較してください。
初回のモデルダウンロードやエンジン生成は比較から除外します。

```powershell
New-Item -ItemType Directory -Force .benchmarks
ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=1920x1080:rate=24 -frames:v 24 -c:v libx264 -preset ultrafast -crf 18 .benchmarks/input.mp4

.venv/Scripts/python.exe scripts/benchmark_render.py --runs 3 --result .benchmarks/render.json -- --no-config -i .benchmarks/input.mp4 --benchmark --backend tensorrt --device cuda --precision float16 --denoise-model models/drunet_color.pth --interpolate-model models/rife4.26.pkl --interpolate-factor 3 --upscale-model models/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth --tensorrt-opt-profile 5 --cwd .benchmarks

.venv/Scripts/python.exe scripts/benchmark_frames.py --result .benchmarks/frames.json
```

`benchmark_render.py`は`--`以降をCLIへ渡し、各回のログ、準備を含む経過時間、
レンダラーの処理時間、中央値をJSONに保存します。エラー終了した測定は採用しません。
`benchmark_frames.py`は変更前の変換手順を同じプロセスで再現し、出力一致も検証します。

実際の設定でエンコード込みを測る場合は、別の測定用TOMLで短い区間と専用の出力先を指定し、
`benchmark = false`にして、`benchmark_render.py ... -- --config 測定用.toml`を使います。
複数回同じ出力先へ書く場合は、その測定用出力だけを上書きする設定が必要です。
