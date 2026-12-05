# MolmoAct2 を SO-101 2台で動かす手順

学習済みの VLA「MolmoAct2」を、自分でデータを集めずに SO-101 で動かす（ゼロショット）ための手順です。
このリポジトリは follower を2台使うので、**2台それぞれに MolmoAct2 を当てます**。

使うチェックポイントは [`lerobot/MolmoAct2-SO100_101-LeRobot`](https://huggingface.co/lerobot/MolmoAct2-SO100_101-LeRobot) です。
単腕版の手順は [Adwaver4157/lecture_lerobot_teleop の molmoact2_so101_ja.md](https://github.com/Adwaver4157/lecture_lerobot_teleop/blob/main/docs/molmoact2_so101_ja.md) を参照してください。

> **検証状況（2026-12-05）**: コマンドの組み立て、カメラ構成の解決、`dual-eval` のチャンク管理
> （左右の行動が混ざらないこと）は、ハードウェアを模したテストで確認済みです。使用している lerobot の
> API が v0.7.0 に実在することも確認しました。
> **実機での動作、モデルの読み込み、ZMQ カメラサーバーの実フレーム転送は未確認**です。
> 最初の1回は運営に立ち会ってもらい、必ず `--connect-only` から始めてください。

## なぜ「2台それぞれ」なのか

MolmoAct2 の SO-100/101 版は、**単腕のデータだけで学習されています**。

- 入力: 画像2枚 + 関節6個
- 出力: 30ステップ分の関節指令 × **6関節**

双腕ロボット（lerobot の `bi_so_follower`）は12関節なので、数が合いません。しかも **lerobot は関節数の不一致をエラーにしません**。
MolmoAct2 の関節補正は `state[..., :6]` と先頭6要素にしか適用されないため、12関節を渡すと
**片方の腕だけ補正され、もう片方は補正なしのまま動きます**。エラーも出ません。

そのため、このリポジトリでは**各アームを単腕として別々に駆動します**。
`pixi run dual-eval` が1つのモデルを2本のアームで共有し、それぞれに6関節の指令を出します
（1本ずつ動かしたい場合は `pixi run eval --follower ...`）。

2本は互いの状態を知らないので、**協調動作はしません**。同時に動かしても「同じ作業を2台が並行してやる」だけです。

## 0. 必要なもの

| 項目 | 条件 | 根拠 |
|---|---|---|
| PC | Linux + NVIDIA GPU | LeRobot 公式ドキュメントが NVIDIA GPU 必須としている |
| GPU メモリ | 約11GB（モデル1つ）。プロセスを2つ立てる場合のみ約22GB | `bfloat16` 時。下記「GPU メモリ」参照 |
| ディスク | 空き 50GB 以上 | 重みを2つ（各 21.8GB）ダウンロードするため |
| カメラ | **3台で足ります**（俯瞰1台を共有 + 手首2台） | チェックポイントが1本につき画像2枚を前提にしている |
| アーム | follower 2台（leader は不要） | ポリシーが follower を直接動かす |

ダウンロードが2つになるのは、LeRobot 版の重みに加えて、元の `allenai/MolmoAct2-SO100_101` も丸ごと取得する実装になっているためです。

### GPU メモリについて

モデルカードには「bf16 でおよそ12〜16GB」とありますが、これは**推論中の定常値**です。
LeRobot 0.7.0 は `model.safetensors`（fp32 で21.8GB）を**dtype を変換する前にまるごと転送先デバイスへ読み込む**ため、
`--policy.dtype=bfloat16` を付けていても読み込みの瞬間に21.8GB必要になります。

このリポジトリの `pixi run eval` は `scripts/rollout_cpu_load.py` を経由し、重みを一度CPUに読んでから
キャスト済みのモデルをGPUへ移すので、**GPU側のピークが約11GBに収まります**。

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
```

| GPU メモリ | 判断 |
|---|---|
| 16GB | **5-a（モデル1つで2本同時）** が基本。記録したいときは 5-b。5-c は不可 |
| 24GB 以上 | 5-a / 5-b に加えて、プロセスを2つ立てる 5-c も可能（約11GB × 2） |

5-a と 5-c はどちらも「2本が同時に動く」点は同じで、違いはGPUメモリと推論頻度です。
5-a はモデル1つをGPUで取り合うので1本あたりの推論頻度が半分になり、5-c は各プロセスが
自分のモデルを持つので頻度は落ちませんが、メモリを2倍使います。

## 1. アームを準備する

4台（leader 2台 + follower 2台）を登録します。MolmoAct2 を動かすだけなら follower 2台で足りますが、
テレオペやデータ収集もするなら4台とも登録してください。

```bash
pixi run set-port follower_left
pixi run set-port follower_right

pixi run check     follower_left     # モーターの疎通と可動域を確認
pixi run calibrate follower_left
pixi run calibrate follower_right

pixi run arms                        # 登録内容を確認
```

**校正は丁寧に行ってください。** このモデルは関節角の絶対値（度）を入力と出力に使います。
校正の最初の「全関節を可動域の真ん中にする」がずれると、その分だけ指令もずれます。
真ん中の姿勢の見本は[公式の校正動画](https://huggingface.co/docs/lerobot/main/en/so101#calibration-video)で確認してください。

2本とも同じ精度で校正してください。片方だけずれていると、成功率の比較が意味を持たなくなります。

## 2. MolmoAct2 用の環境を入れる

通常のハンズオン環境とは別の環境 `molmoact2` を用意してあります。既定の環境は変わりません。

```bash
pixi install                 # 既定環境（camera-server はこちらで動く）
pixi install -e molmoact2
pixi run -e molmoact2 python -c "import torch; print(torch.cuda.is_available())"   # True になること
```

`pixi.toml` に `pyzmq` を追加してあります（lerobot は使わない robot extra 経由でしか入れてくれないため）。
2本同時実行には両方の環境に必要なので、**`pixi install` と `pixi install -e molmoact2` の両方**を実行してください。

以降、MolmoAct2 を使うコマンドは `pixi run -e molmoact2 ...` の形で実行します。

すでに入っているか確かめるには:

```bash
pixi run -e molmoact2 python -c "from lerobot.policies.molmoact2 import MolmoAct2Policy; print('env OK')"
```

## 3. 重みを先にダウンロードする（約 44GB）

当日の回線で落とすと時間がかかるので、事前に済ませます。

```bash
pixi run -e molmoact2 hf download lerobot/MolmoAct2-SO100_101-LeRobot
pixi run -e molmoact2 hf download allenai/MolmoAct2-SO100_101
```

両方が完全に揃っているかの確認（途中まで落ちている状態も検出できます）:

```bash
pixi run -e molmoact2 python -c "
from huggingface_hub import snapshot_download
for r in ['lerobot/MolmoAct2-SO100_101-LeRobot', 'allenai/MolmoAct2-SO100_101']:
    try:
        print('OK      ', r, '->', snapshot_download(r, local_files_only=True))
    except Exception as e:
        print('MISSING ', r, '(', type(e).__name__, ')')
"
```

片方でも `MISSING` なら、当日の枠内では落としきれません（21.8GB × 2）。事前に確認してください。

## 4. カメラを登録する（3台構成）

チェックポイントはカメラ名 `cam0` と `cam1` を期待します。モデルカードによると、2台の順番はどちらでも構いません。

**俯瞰カメラ1台を2本で共有し、手首カメラを1本ずつ**に付けるのが基本構成です。合計3台で済みます。

```bash
pixi run find-cameras opencv          # 番号を調べる（保存画像でどれがどれか確認）

pixi run set-camera cam0 --follower shared         --index 0   # 俯瞰（両方の腕が使う）
pixi run set-camera cam1 --follower follower_left  --index 1   # 左の手首
pixi run set-camera cam1 --follower follower_right --index 2   # 右の手首

pixi run arms                         # 登録内容を確認
```

`--follower shared` が「どちらの腕からも使える共有カメラ」です。これで各腕が `cam0` + `cam1` の2枚を受け取ります。
左右で同じ `cam1` という名前を使っても、別々の腕に紐づくので衝突しません。

### 俯瞰カメラを2台にする場合

俯瞰を腕ごとに用意できる場合（合計4台）は、**共有の俯瞰と腕ごとの俯瞰を両方登録しておけます**。
再登録なしで、実行時にどちらを使うか選べます。

```bash
pixi run set-camera cam0 --follower follower_left  --index 10
pixi run set-camera cam0 --follower follower_right --index 20
```

同じ名前での重複登録には注意メッセージが出ますが、意図的な使い方なので登録は通ります。

```bash
pixi run -e molmoact2 eval --follower follower_left                      # 俯瞰1台（共有の index 0）
pixi run -e molmoact2 eval --follower follower_left --no-shared-cameras  # 俯瞰2台（左専用の index 10）
```

どちらの場合もモデルから見れば `cam0` / `cam1` の2枚で、名前は変わりません。
実行時にどちらが使われたかが表示されるので、毎回確認してください。

```
follower_left cameras: cam0=shared index 0 (NOT this arm's index 10; drop --shared-cameras to use that), cam1=own index 1
follower_left cameras: cam0=own index 10, cam1=own index 1
```

### カメラ名が合わない場合

すでに `front` などの名前で登録してある場合は、登録を変えずに実行時に読み替えることもできます（手順5のコマンドに追加）。

```bash
--rename_map='{"observation.images.front": "observation.images.cam0", "observation.images.wrist": "observation.images.cam1"}'
```

名前が合っていないと、起動時に `Visual feature mismatch between policy and robot hardware.` で止まります。

> **注意**: `--rename_map` を指定すると、lerobot のカメラ名チェックが**丸ごとスキップされます**。
> できるだけ `cam0` / `cam1` で登録して、`--rename_map` は使わないほうが安全です。

### USB 帯域について

カメラ3台を1台のPCにつなぐと帯域を食います。`failed to set fps` が出たら:

```bash
pixi run set-camera cam0 --follower shared --index 0 --fourcc MJPG   # 圧縮して転送量を下げる
pixi run set-camera cam0 --follower shared --index 0 --width 320 --height 240 --fps 15
```

可能なら、別々のUSBコントローラに分散して挿してください。

## 5. 実機で動かす

**基本は 5-a（モデル1つで2本同時）です。** GPU 16GB で動き、カメラサーバーも要りません。
データセットを記録したいときだけ 5-b を使ってください。

### 5-a. 2本同時・モデル1つ — これが基本

ポリシーを**1つだけ**ロードして、2本のアームに交代で推論を回します。
GPU上の重みが1本分（約11GB）で済むので、**16GBのGPUでも2本動きます**。

```bash
pixi run -e molmoact2 dual-eval \
  --policy lerobot/MolmoAct2-SO100_101-LeRobot \
  --task-left  "pick up the red cube" \
  --task-right "pick up the blue cube" \
  --max-rel 5
```

| オプション | 意味 |
|---|---|
| `--task-left` / `--task-right` | 各腕への英語の指示文。別々の作業をさせられます |
| `--max-rel` | 1ステップで動ける角度の上限（度）。既定 5。**最初は 2 から** |
| `--duration` | N秒で自動停止（既定 0 = Ctrl+C まで） |
| `--connect-only` | 接続確認だけして終了。**アームは動きません** |
| `--no-shared-cameras` | 俯瞰を腕ごとに用意している場合（カメラ4台構成） |
| `--dtype` | 既定 `bfloat16`。24GB 以上あれば `float32` も可 |

**俯瞰カメラはこのプロセスが1度だけ開いて両腕に配ります。** `camera-server` も `--shared-server` も
不要です。1プロセスなので、USBデバイスの取り合いが起きません。

**アームごとに観測・行動チャンク・キューが独立しています。** 左右で行動が混ざることはありません。

#### 初回の手順

いきなり本番を流さず、3段階で進めてください。

```bash
# ① 接続確認のみ。アームは動きません
pixi run -e molmoact2 dual-eval --task-left t --task-right t --connect-only

# ② 短く・遅く。ログに推論時間が出ます
pixi run -e molmoact2 dual-eval \
  --task-left  "pick up the red cube" \
  --task-right "pick up the blue cube" \
  --max-rel 2 --duration 15

# ③ 問題なければ通常運用
pixi run -e molmoact2 dual-eval --task-left ... --task-right ... --max-rel 5
```

②で次のようなログが出ます。この **X ms** を記録しておいてください。

```
follower_left: inference 1 took 850 ms -> 30 steps
```

#### 動きが「1秒動いて1秒待つ」になる理由

既定の同期推論では、次のチャンクを計算している間ロボットが止まります。これは**単腕でも起きる**
MolmoAct2 の性質です。5-a ではGPUを2本で交代利用するため、待ちがおよそ2倍になります。

1回の推論で30ステップ＝約1秒分の行動が出るので、各腕は「約1秒動いて、約1秒待つ」動きになります。
**成功率の測定には支障ありませんが、動きのなめらかさを評価したい用途には向きません。**

待っている間、アームは最後の指令位置を保持します（脱力はしません）。

改善したい場合は、上で記録した X を使って判断します。

| 条件 | 見込み |
|---|---|
| 2 × X < 1000ms | 先読みや RTC（`--inference.type=rtc`）で待ちを減らせる見込みがあります |
| 2 × X > 1000ms | GPU の計算量が足りていません。実装を変えても解決しません |

> 技術的な注意: lerobot の `policy.select_action()` は**ポリシー内部に行動キューを1つ持つ**ため、
> 2本のアームで共有すると互いの行動を受け取ってしまいます（エラーは出ません）。この実装は
> `policy.predict_action_chunk()` を使い、キューをアームごとに自前で持つことでこれを回避しています。

**データセットは記録されません。** 記録したい場合は 5-b を使ってください。

### 5-b. 1本ずつ — データセットを記録したいとき

`lerobot-rollout` をそのまま使うので、`rollout_` データセットが保存され、あとから
`pixi run viz` で見返せます。

```bash
# 左腕
pixi run -e molmoact2 eval --follower follower_left \
  --policy lerobot/MolmoAct2-SO100_101-LeRobot \
  --task "pick up the red cube" \
  --repo-id rollout_molmoact2_left \
  --episodes 3 \
  --max-rel 5 \
  --policy.dtype=bfloat16

# 終わってから右腕（--repo-id を必ず変える）
pixi run -e molmoact2 eval --follower follower_right \
  --policy lerobot/MolmoAct2-SO100_101-LeRobot \
  --task "pick up the blue cube" \
  --repo-id rollout_molmoact2_right \
  --episodes 3 \
  --max-rel 5 \
  --policy.dtype=bfloat16
```

- `--follower`: どちらの腕を動かすか。**2台登録されている場合は必須**です（省略するとエラーになります）
- `--repo-id`: `rollout_` 始まりが必須です。**左右で別の名前にしてください**
- 推論デバイスは自動で選ばれます（GPU があれば `cuda`）。明示するなら `--device cuda` です
- 1エピソードの長さを変えるには `--dataset.episode_time_s=30` のように足します
- 待ちを減らせるか試すなら `--inference.type=rtc` を足します（MolmoAct2 は flow-matching なので
  対象ですが、**このリポジトリでは未検証**です）

初回は重みの読み込みに時間がかかります。モデルカードによると、最初の数回の推論はウォームアップで遅くなります。

### 5-c. 2本同時・プロセス2つ — GPU 24GB 以上のとき

各プロセスが自分のモデルを持つので推論頻度は落ちませんが、**GPUメモリを2倍使います**。
16GB では動きません（5-a を使ってください）。

俯瞰カメラを共有している場合、2つのプロセスが同じ USB デバイスを同時に開くことはできません。
`scripts/camera_server.py` が俯瞰カメラを1度だけ開いて ZMQ で配信し、両方の実行がそれを購読します。

端末を3つ使います。

```bash
# 端末1：共有カメラを配信したまま放置する
pixi run camera-server
#   serving 'cam0': device 0 at 640x480
#   publishing on tcp://*:5555 at 30 fps — Ctrl+C to stop
```

```bash
# 端末2：左腕
pixi run -e molmoact2 eval --follower follower_left --shared-server \
  --policy lerobot/MolmoAct2-SO100_101-LeRobot \
  --task "pick up the red cube" \
  --repo-id rollout_molmoact2_left \
  --episodes 3 --max-rel 5 --no-display \
  --policy.dtype=bfloat16
```

```bash
# 端末3：右腕（同時に起動してよい）
pixi run -e molmoact2 eval --follower follower_right --shared-server \
  --policy lerobot/MolmoAct2-SO100_101-LeRobot \
  --task "pick up the blue cube" \
  --repo-id rollout_molmoact2_right \
  --episodes 3 --max-rel 5 --no-display \
  --policy.dtype=bfloat16
```

`--shared-server` を付けると、**共有カメラだけ**が ZMQ 経由になります。手首カメラは各腕専用なので直接開いたままです。

実行時に、実際に使われるカメラがどこから来たか毎回表示されます。意図と違っていたらそこで止めてください。

```
follower_left cameras: cam0=shared via the server at 127.0.0.1:5555, cam1=own index 1
```

```
--robot.cameras={ cam0: {type: zmq, server_address: 127.0.0.1, port: 5555, camera_name: cam0, ...},
                  cam1: {type: opencv, index_or_path: 1, ...}}
```

- サーバーは**先に起動**してください。後から起動すると購読側が接続に失敗します
- 別PCで配信する場合は `--server-addr <host>:<port>` を指定します
- 両方に `--no-display` を付けてください。Rerun ビューアが2つ立つとメモリとCPUを食い、制御ループの周波数が落ちます

**知っておくべき制約:**

- 共有カメラは **JPEG（quality 80）にエンコードして転送**されます。直接開く場合より画質がわずかに落ち、遅延が増えます。手首カメラは影響を受けません
- 2本は**非同期**です。それぞれが独立に最新フレームを読んで独立に推論するので、動きは揃いません
- 俯瞰カメラは**両方の腕を映します**。待機中・動作中のもう1本が画像に写り込むため、これが誤作動の原因になることがあります（下記参照）
- カメラサーバーが落ちたり固まったりすると、購読側は**10秒待ってから TimeoutError で停止します**。古いフレームで動き続けることはありません。停止までの間アームは最後の指令位置を保持します

## 6. 安全のために

- 最初の実行は `--connect-only` で接続だけ確認し、次に `--max-rel 2 --duration 15` から始めます
- アームの周りに物を置かず、片手を電源か Ctrl+C に置いて始めます
- **2本同時に動かす場合は、1本につき1人が見る役につく**こと。1人で2本は見られません
- `--max-rel 5` を外すのは、動きが妥当だと確かめてからにします。不安なら `--max-rel 3` から始めます
- `Ctrl+C` で止まります。プログラムが終了するときモーターのトルクが切れて**アームが脱力して落ちる**ので、支える準備をしておきます
- 毎回同じ初期姿勢から始めます。想定外の動きをしたら、まず止めてから議論します
- **肩と肘が逆方向に動く場合はすぐ止めてください。** このチェックポイントは古い関節の取り決めで学習されており、
  LeRobot 版には符号と 90 度のずれを直す補正（`joint_signs` / `joint_offsets`）が入っています。
  逆に動くなら、補正が効いていないか、校正がずれています

## 7. うまく動かないとき

| 症状 | 見るところ |
|---|---|
| `'follower_left' is not registered yet` | `pixi run set-port follower_left` を実行したか |
| `Both followers are registered — pick one with --follower` | `--follower follower_left` などを付ける |
| `Visual feature mismatch ...` | カメラ名が `cam0` / `cam1` になっているか、`--rename_map` を付けたか |
| `transformers` が無いというエラー | `-e molmoact2` を付け忘れている |
| CUDA のメモリ不足 | `--policy.dtype=bfloat16` を付ける。5-c（プロセス2つ）を使っているなら **5-a の `dual-eval` に切り替える**（モデル1つで済みます）。他のプロセスが GPU を使っていないか |
| 各腕が「1秒動いて1秒待つ」 | 同期推論の仕様です。5-a の「動きが…待つ理由」を参照。ログの推論時間 X を確認してください |
| `dual-eval` で片腕だけ動かない | その腕の校正を確認（`pixi run calibrate follower_right`）。起動時のカメラ一覧に両腕分が出ているか |
| カメラが `device busy` で開けない | 俯瞰を共有したまま2本同時に起動している。`pixi run camera-server` + `--shared-server` を使うか、逐次実行にする |
| `No module named 'zmq'` | `pixi install` を実行する。pyzmq は lerobot が使わない extra 経由でしか入らないため、このリポジトリで明示的に指定しています。molmoact2 環境でも使うので `pixi install -e molmoact2` も |
| ZMQ カメラの接続に失敗する | `pixi run camera-server` を先に起動したか。`--server-addr` のホスト/ポートが合っているか |
| 動きがとても遅い・固まる | ログの `device=` が `cpu` になっていないか（`--device cuda` を明示）。`--no-display` を付ける |
| 的外れな動きをする | 指示文を具体的にする、照明と背景を単純にする、俯瞰にもう1本の腕が写り込んでいないか確認する |
| 片方の腕だけ挙動がおかしい | その腕の校正をやり直す。`pixi run check follower_left` でモーターを確認する |

### 俯瞰カメラにもう1本の腕が写る問題

俯瞰カメラは両方の腕を映します。MolmoAct2 は「画像の中にアームが1本ある」前提のデータで学習されているので、
**もう1本が写り込むと誤作動の原因になりえます**。

対策:

- 逐次実行するときは、使わない側の腕を**俯瞰の画角外に退避**させる（根元から畳んでおく）
- または俯瞰カメラを、片方の作業領域だけを映す角度に置く
- 俯瞰を2台にして `--no-shared-cameras` を使う（カメラが4台必要）

成功率が低かった場合、ここは最初に疑う候補です。「俯瞰にもう1本が写っている / いない」を条件に入れて
それぞれ5回ずつ測れば、そのまま比較表の1行になります。

## 8. 成功率を測る

実行する前に、**何を成功とするか**を決めてください（例:「30秒以内に立方体がボウルの中に入る」）。
条件ごとに**5回**実行し、試行の間はシーンを手で戻します。

| 条件 | 指示文 | 成功 / 5 | 失敗の仕方 |
|---|---|---|---|
| 左腕・ベースライン | pick up the red cube and put it in the bowl | | |
| 右腕・ベースライン | | | |
| 2本同時 | | | |
| （変更した条件） | | | |

`--repo-id` を条件ごとに分けておくと、あとから `pixi run viz --repo-id <name> --episode 0` で見返せます。

## 参考

- [LeRobot: MolmoAct2 Policy](https://huggingface.co/docs/lerobot/main/en/molmoact2)（インストール、`lerobot-rollout` での実機実行、関節の補正）
- [allenai/MolmoAct2-SO100_101](https://huggingface.co/allenai/MolmoAct2-SO100_101)（元のモデルカード。GPU メモリ、カメラ順、安全上の注意）
- [MolmoAct2 のブログ記事](https://allenai.org/blog/molmoact2)
- [単腕版の手順（Adwaver4157/lecture_lerobot_teleop）](https://github.com/Adwaver4157/lecture_lerobot_teleop/blob/main/docs/molmoact2_so101_ja.md)
