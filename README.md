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
- 元の階層を保ち、`episode.mp4.enhanced.mkv` のように保存します。
- 出力フォルダは入力フォルダの外側を指定してください。
- 既存出力はスキップします。置き換える場合は `--overwrite` を指定します。
- 動画ごとに別プロセスで順番に処理し、失敗しても残りを続行します。
- 最後に成功・スキップ・失敗件数と失敗ファイルを表示します。1件でも失敗すると終了コードは1です。
- 一括処理では完了した動画だけを出力先に保存します。失敗した動画の一時出力は削除します。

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
