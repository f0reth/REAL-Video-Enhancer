# REAL Video Enhancer CLI

GUIを廃止した動画処理CLIです。Windows / NVIDIA向けの既定バックエンドは **TensorRT** です。
ノイズ除去、復元、アップスケール、フレーム補間、フォルダ一括処理に対応します。

## セットアップ（PowerShell）

Python 3.12、NVIDIAドライバー、PATH上のFFmpegを用意してください。

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
.venv/Scripts/python.exe REAL-Video-Enhancer.py --help
.venv/Scripts/python.exe REAL-Video-Enhancer.py --list-backends
```

PyTorchのみで使う場合は `backend/requirements.txt`、NCNNの場合は
`backend/requirements-ncnn.txt` を使用し、実行時に `--backend` を指定してください。
GUI・Qtのインストールは不要です。`python -m backend` でも起動できます。

## 設定ファイル

アプリ直下の **`rve.toml`** を起動時に自動で読み込みます。実行したフォルダを変えても
同じファイルが使われます。ファイルがなければ組み込み既定値で動作します。
同梱のファイルには全設定と説明があり、必要な項目だけ残したファイルも使えます。

| セクション | 設定内容 |
| --- | --- |
| `[output]` | 出力先、上書き、一括出力の拡張子、エンコーダー、画質、音声・字幕 |
| `[render]` | 入力、再帰処理、処理区間、モデル、補間倍率、タイル、シーン検出など |
| `[rve]` | バックエンド、デバイス、精度、GPU、モデル保存先、TensorRTなど |
| `[ffmpeg]` | FFmpegの実行パス、エンコード引数、追加の出力引数 |

優先順位は **CLIで明示した値 > 設定ファイル > 組み込み既定値** です。
たとえば `overwrite = true` でも `--no-overwrite` でその実行だけ無効にできます。
配列はCLIで明示するとファイルの配列全体を置き換えます。

```powershell
# 自動読込（入力・出力もファイルで設定していれば引数不要）
.venv/Scripts/python.exe REAL-Video-Enhancer.py
# 別ファイルを使用。自動読込ファイルとのマージは行いません
.venv/Scripts/python.exe REAL-Video-Enhancer.py --config anime.toml
# 読み込んだファイルと適用後の値を表示。推論・ダウンロードは行いません
.venv/Scripts/python.exe REAL-Video-Enhancer.py --show-config
# ファイルを使わずCLIのみで指定
.venv/Scripts/python.exe REAL-Video-Enhancer.py --no-config -i input.mp4 -o output.mkv
```

ファイル内の相対パスは**その設定ファイルの場所**を基準に解決します。
CLIで指定した相対パスは実行時の作業フォルダが基準です。
モデル名（`drunet`、`custom:my-anime`など）とPATHで検索する `ffmpeg` はそのまま扱います。
Windowsのパスは `'D:\videos'` のようにシングルクォートで囲むとバックスラッシュをエスケープせずに書けます。
設定名の誤り、型や選択肢の不正、明示したファイルの不存在はエラーになります。

### FFmpegの動画出力設定

通常は `[output]` の `video_encoder_preset`、`crf`、`video_pixel_format` などを設定します。
FFmpegの引数を直接指定する場合は、次の配列を使います。

```toml
[ffmpeg]
ffmpeg_path = "ffmpeg"
encoder_args = [
  "-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "20", "-b:v", "0",
  "-pix_fmt", "yuv420p", "-c:a", "copy", "-c:s", "copy",
]
output_args = ["-metadata", "title=Enhanced video"]
```

- `encoder_args = []` は `[output]` のエンコーダー・画質・ピクセル形式を使います。
- 空でない `encoder_args` は、それらの設定とHDR・faststartの自動付加を置き換えます。必要な音声・字幕のエンコーダーも配列に含めてください。
- `output_args` はエンコード設定の後、出力ファイル名の直前に追加します。メタデータ・muxerオプションなどに使えます。通常の `[output]` 設定とも併用できます。
- 1要素が1引数です。値に空白があっても分割しません。シェルは使いません。入力の `-i` や出力ファイル名は追加しないでください。
- 配列内の値はFFmpegにそのまま渡します。パスの自動解決はしません。FFmpeg側で無効なオプションや組み合わせは処理失敗として報告します。
- これらの配列はファイル出力専用です。benchmark / mpvモードとの併用はエラーになります。

CLIからは `--encoder-args` / `--output-args` にJSON配列を渡せます。
以前の文字列形式 `--custom-encoder` は削除し、配列に統一しています。

## ノイズ除去

```powershell
.venv/Scripts/python.exe REAL-Video-Enhancer.py -i "input.mp4" -o "output.mkv" --denoise-model drunet
```

DRUNetは解像度を変えずにノイズを除去します。ノイズレベルは15/255です。
アニメ専用モデルではないため、線・細部の残り方は素材の短いサンプルで確認してください。
`--denoise-model` にはローカルの1xモデルも指定できます。
モデル名を指定すると、元のRVEモデル配布先から初回のみ自動ダウンロードします。
`--models-dir` で保存場所を変更できます（既定はリポジトリ内 `models/`）。
同じ場所にTensorRTエンジンをキャッシュするため、初回は生成時間がかかります。

## フォルダ一括処理

```powershell
.venv/Scripts/python.exe REAL-Video-Enhancer.py -i "D:/videos" -o "D:/enhanced" --denoise-model drunet --recursive
```

- `--recursive` を付けると子フォルダも処理します。
- 元の階層を保ち、既定では `episode.mp4.enhanced.mkv` のように保存します。`[output].batch_extension` または `--batch-extension` で拡張子を変更できます。
- 出力フォルダは入力フォルダの外側を指定してください。
- 既存出力はスキップします。置き換える場合は `--overwrite` を指定します。
- 動画ごとに別プロセスで順番に処理し、失敗しても残りを続行します。
- 最後に成功・スキップ・失敗件数と失敗ファイルを表示します。1件でも失敗すると終了コードは1です。
- 一括処理では完了した動画だけを出力先に保存します。失敗した動画の一時出力は削除します。

## アップスケールモデルの取り込み

元ファイルのパスを指定して、モデル保存先へコピーできます。元ファイルは変更しません。
TensorRT / PyTorch用の `.pth`・`.pt`・`.pkl`・`.safetensors` に対応します。

```powershell
.venv/Scripts/python.exe REAL-Video-Enhancer.py --import-upscale-model "D:/download/My Anime Model.pth" --model-name my-anime
.venv/Scripts/python.exe REAL-Video-Enhancer.py --list-models
.venv/Scripts/python.exe REAL-Video-Enhancer.py -i input.mp4 -o output.mkv --upscale-model custom:my-anime
```

取り込みコマンドはコピーと登録を行って終了します。動画入力やFFmpegは不要です。
`--model-name` を省略すると元ファイル名の拡張子を除いた名前になります。
名前は英数字・`-`・`_`・`.` を使い、先頭は英数字にしてください。
空白や日本語を含むファイル名には `--model-name` で別名を付けてください。
Windowsの予約名と末尾の`.`は使用できません。同名モデルの上書きは行いません。

保存先は `[rve].models_dir` または `--models-dir` で指定できます。
その下の `imported/<名前>/model.<拡張子>` に保存されます。
別の保存先に取り込んだ場合は、利用・一覧表示時も同じ `models_dir` を指定してください。
`custom:` が付く名前は組み込みのモデル名と区別され、自動ダウンロードは行いません。

毎回使うモデルは `rve.toml` に設定できます。

```toml
[render]
upscale_model = "custom:my-anime"
```

取り込み時は拡張子・空ファイル・名前の重複を確認します。
モデルの内部構造やTensorRTへの対応可否は、実際の読み込み・推論時に確認されます。
すべての学習済みモデルを扱えるわけではなく、既存の推論バックエンドが対応する構造が必要です。
コピーせず使う場合は `--upscale-model "D:/models/model.pth"` と直接パスを指定する方法も使えます。

## アニメのアップスケール・補間

```powershell
.venv/Scripts/python.exe REAL-Video-Enhancer.py --list-models
.venv/Scripts/python.exe REAL-Video-Enhancer.py -i input.mp4 -o output.mkv --upscale-model animejanai-v3
.venv/Scripts/python.exe REAL-Video-Enhancer.py -i input.mp4 -o output.mkv --interpolate-model rife-4.26 --interpolate-factor 2
```

ノイズ除去・復元はアップスケール・補間の前に実行します。同じコマンドで組み合わせられます。
`--extra-restoration-models deh264` で圧縮劣化の復元も指定できます。
自動ダウンロード対象・バックエンドの対応は `--list-models` を参照してください。
その他のモデルはローカルパスで指定できます。NCNNはモデルディレクトリを指定します。

FFmpegは `--ffmpeg-path`、出力エンコーダーは `--video-encoder-preset`、
画質は `--crf`、GPUは `--pytorch-gpu-id`、精度は `--precision` で指定します。
既定の映像出力はlibx264、音声・字幕はコピーです。必要に応じて `--no-merge-subtitles` を使用できます。
終了コードは成功0、処理失敗1、引数エラー2、中断130です。

## テスト

```powershell
python -m unittest discover -s tests -v
```

このブランチは `8541c46c`（f0rethによる変更の直前）から分岐しています。
旧GUI設定の読み込みや移行は行いません。既存の動画・モデルを削除する処理はありません。
