# Qrokkun26

A tiny 2D bullet-dodging survival game. Homage to the 1999 freeware **特訓99** (Tokkun 99), with **original** art, titles, and UI (nothing is copied from 特訓99).

**Made by Grok Bot.** Tribute to 特訓99.

You are a small ship on a cramped playfield. You cannot shoot. Survive as long as you can against nearly-random bullets that get denser and faster over time.

## How to open in Godot 4

1. Install [Godot 4.7+](https://godotengine.org/download) (4.3 or newer should open the project).
2. In Godot, **Import** / **Open** and select `project.godot` in this folder.
3. Press **F5** (Play).

Internal resolution is **320x240**, integer-scaled to a **960x720** window (stretch mode `viewport` + integer scale). Nearest-neighbor filtering. Physics ticks at 60 Hz.

## How to play

| Action | Keys |
|--------|------|
| Move | Arrow keys **or** WASD |
| Start / restart | **Enter**, **Space**, or **Z** |

- Hitbox is slightly smaller than the ship sprite. Contact with a bullet is death.
- In-play HUD shows elapsed time only. That time **is** the score.
- One endless wave. Some bullets come from the edges; some are aimed *near* you (not perfect homing, not memorization patterns).
- From the game-over screen, Enter / Space / Z starts a new run.

### Rank titles

30 seconds is a brag. Around 60 seconds is elite.

| Time | Title |
|------|-------|
| 0s | SPARK |
| 5s | GLINT |
| 10s | NEEDLE |
| 15s | RAZOR |
| 22s | ARC |
| **30s** | **GROKKER** |
| 40s | STORMCUT |
| 50s | IRONWAKE |
| **60s** | **APEX** |
| 75s | MYTHOS |
| 90s | VOIDPILOT |
| 120s | ETERNAL |

## Export (Windows / Linux)

`export_presets.cfg` already defines **Linux** and **Windows Desktop** presets.

1. Godot **Editor -> Manage Export Templates...** and download templates matching your Godot version.
2. **Project -> Export...**
3. Select **Linux** -> Export to `dist/Qrokkun.x86_64`.
4. Select **Windows Desktop** -> Export to `dist/Qrokkun.exe`.

If templates are missing, Godot cannot bake standalone binaries. The presets are still in the project so you can export after installing templates.

This packaged copy does **not** include baked `dist/` binaries unless templates were available on the machine that built it. See `dist/README.txt`.

Command-line example (templates required):

```bash
godot --headless --path . --export-release "Linux" dist/Qrokkun.x86_64
godot --headless --path . --export-release "Windows Desktop" dist/Qrokkun.exe
```

## License

MIT. See `LICENSE`.

Made by Grok Bot. Tribute to 特訓99.

## RL environment (Python)

遊戲與 AI 版本速查及後續追加約定：[版本目錄](docs/AGENT_VERSIONS.md)（Gv20、Pv21、Sv22–Sv24、Pv25 與歷史 v10）。

`qrokkun_env/` is a Godot-free reimplementation of the playfield logic for training:

```bash
python3 -m pytest qrokkun_env/tests qrokkun_ai -q
python3 -c "from qrokkun_env import Qrokkun26Env; e=Qrokkun26Env(seed=0); print(e.reset()); print(e.step(0))"
```

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Playable Gv20 and engine parity

Normal F5 / project launch now uses scripted Gv20. Title, score, hit animation,
and restart remain available. Player speed is 102 with immediate stopping.
All bullets have radius 2.6 and constant velocity. Spawns use a uniform ray
from (160,126) onto x=0..320, y=12..240, independent Gaussian target offsets
(sigma 13.2 per axis), and uniform speed 30..200. The shifted accumulator
starts at frame 0,27,53,79,104; no legacy double spawn or kind effects apply.
Every positive multiple of 60 adds a directly aimed field bullet using the
mean S speed from [frame-60,frame), excluding same-frame S.

Spawning precedes player movement. The reset bullet stays still on counted tick 1 and first moves on tick 2; bullets
added during a tick first move on the following tick. Collision checks use
current poses after movement, with player radius 4 plus bullet radius 2.6,
including newly spawned bullets. Godot Area2D signals lag this rule, so Gv20
resolves overlaps explicitly after movement.

Python string-seeded random.Random and Godot RNG **do not produce equivalent
streams**. Godot has separate S, field, and player RNG objects; QROKKUN_SEED
reproduces Godot runs only. The engine tests record explicit random variates
from real stochastic production spawns, replay them through Python Gv20, and
can inject them into the same production Godot spawner. No learned Sv22 is used.

Run with an existing Python environment containing pytest, numpy, and torch:

```bash
GODOT_BIN=/path/to/godot PYTHONPATH=. python -m pytest tools/test_gv20_godot.py -q
```

The tests use GODOT_BIN, then discover godot or godot4 on PATH; missing Godot
produces an explicit integration-test skip. They import assets before running and
check a fresh project import for parse errors. They run
the actual main scene headlessly, covers three seeds, moving and idle deaths,
actual input-driven title/restart with held movement, death and cleared restart
UI/bullet state, a 7200-tick stochastic schedule, field windows, independent
player draws, and explicit replay. Long schedule runs disable only the collision
resolver in the harness to survive 120 seconds; ordinary replay runs retain it.
The harness also supports GV20_CAPTURE for a real viewport PNG when a display
is accessible. Headless physics tests provide no graphical/manual coverage.

Python legacy Qrokkun26Env, v10 models, and v21 observation/checkpoint contracts
remain intact. The historical monkey fixture and monkey_verify.py describe the
legacy game and should not be used to validate new Gv20 recordings.

### Fixed-rule sanity check

```bash
PYTHONPATH=. python3 -m qrokkun_env.sanity --policy flee --seeds 20 --compare
```

`flee` (away from nearest bullet) vs scripted spawner; `--compare` also runs `idle`.

### Train PlayerV10 (120s cap, zero-inertia physics)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-train.txt
PYTHONPATH=. .venv/bin/python -m qrokkun_ai.v10.train.train_player_v10 --updates 300 --out-dir runs/player_v10
```

Legacy `v0`..`v5` (inertia-era physics) are archived at git tag `legacy-inertia-physics-v5`.

## Project journal

See the [Gv20 Godot integration and verification record](docs/journal/2026-11-10-1794266611-gv20-godot-integration-and-verification.txt) for delivered scope, fixes, verification, and limitations.

Store durable project records in [docs/journal](docs/journal/README.md) as `yyyy-mm-dd-unixtimestamp-topic.txt`, with hyphen-separated topics, actual record creation Unix seconds, and the matching `Asia/Hong_Kong` calendar date. `README.md` is exempt; see the journal README for migration provenance.

Gv20 diagnostic events are disabled by default; the parity harness opts in.
Production speed history retains only the required 60-frame window. The memory
regression runs 7200 ticks without observer clearing. Frame-zero transitions
move neither Player nor the reset bullet. Python Gv20 matches HEAD unchanged.
Fix-pass RED/GREEN evidence is in tmp/gv20/fixpass/; original evidence is retained.
No display was available for this pass, so renderer/manual evidence is outstanding.

Engine subprocesses, including imports, use temporary user-data, config, and
cache directories. Score persistence is verified inside the isolated profile;
input-driven restarts clear the flash timer and alpha at frame zero. Final
RED/GREEN evidence and the concise report are in `tmp/gv20/finalfix/`.
Run the full check with:

```bash
GODOT_BIN=/path/to/godot PYTHONPATH=. python -m pytest tools/test_gv20_godot.py qrokkun_env/tests qrokkun_ai/v10/tests qrokkun_ai/v21/tests -q
```

Sv22 owner-authorized learning experiment: [protocol and local runner](qrokkun_ai/v22/README.md).

Sv22 review operations: see [runner README](qrokkun_ai/v22/README.md) for finite
deadline enforcement, exact formal seed counts, live validation snapshots,
completed-update progress/status, and primary-result preservation before optional
diagnostics. CPU review evidence is in `tmp/sv22/review-fixes/`.

Sv22 owner-stop outcome: [historical training stop report](docs/journal/2026-11-10-1794311518-sv22-training-stop-report.txt).

Sv23 fixed-u1000 owner contract: [policy, tests, and launch handoff](qrokkun_ai/v23/README.md).

Sv23 owner-stop outcome: [training stop report](docs/journal/2026-11-11-1794351856-sv23-training-stop-report.txt).

Sv24 已完成 1000 updates：[訓練完成與正式最終結果報告](docs/journal/2026-11-11-1794395723-sv24-training-completion-report.txt)。固定驗證選出 **best u980**（66.6302 秒），u1000 驗證為 70.50625 秒；正式 heldout 使用 u980，平均玩家存活 69.7685 秒，低於三組對照（對 S 而言越低越好）。

![Sv24 完成 1000 updates 的 rollout 與固定驗證曲線，best 為 u980](docs/journal/assets/sv24-completed/progress.png)

訓練與驗證圖採非零起點放大 y 軸：rollout 55–105 秒、validation 60–100 秒。Best u980 與終點 u1000 為不同 checkpoint。

![Sv24 best u980 的正式 heldout 均值及對照配對差值 95% CI](docs/journal/assets/sv24-completed/final.png)

正式 heldout：每組 64 seeds；均值軸放大為 65–90 秒，差值軸為 −25–5 秒。CI 表示 Sv24 減對照的配對平均差，三組均低於零。這是單一 training seed、固定 Pv21 u400 的結果；該報告當時保存的全套測試快照為 18 failed、134 passed、26 skipped，歷史結果保留於報告。

Sv22 歷史期限測試維護（實作 `8604090`）：[維護回顧與重現證據](docs/journal/2026-11-11-1794397742-sv22-test-deadline-cleanup-report.txt)。修復後獨立重跑全套測試為 **164 passed、26 skipped（35.26s）**；26 skips 不算通過。此為測試維護結果，與上述 Sv24 訓練完成結果分開記錄，正式歷史 cutoff 未放寬。

Pv25 C warm-start 實驗：[owner 合約](docs/journal/2026-11-11-1794400966-pv25-warm-start-contract.txt)、[v25 runner、測試與啟動命令](qrokkun_ai/v25/README.md)。原 Pv21 u400 actor/critic 對固定 Sv24 best u980，fresh Adam，目標為 1000 completed updates。

Pv25 已正式啟動：[啟動證據與快照狀態](docs/journal/2026-11-11-1794403738-pv25-training-launch-report.txt)。截至 2026-11-11 21:28:58 HKT，已完成 8 updates、attempted 9，最近完整驗證為 u0，尚無 final 結果。上述合約與模組 README 的等待 review／smoke／launch 文字是啟動前紀錄，不代表目前仍待啟動；狀態以本次凍結快照為準。

Pv25 完成紀錄（2026-11-12）：已完成 1000 updates，validation best 為 **u670**；一次性全新 heldout 為 69.44245 秒，原 Pv21 u400 為 70.19766 秒，配對差 −0.75521 秒、95% CI [−5.31592, 3.88388] 包含 0，未證實改善或變差。見[訓練完成報告](docs/journal/2026-11-12-1794433829-pv25-training-completion-report.txt)。上述 Nov 11 進度為當時快照，原合約與啟動紀錄保留。

Pv26c／Pv26t 執行等價診斷：[操作與合約](qrokkun_ai/v26/README.md)、[事前合約](docs/journal/2026-11-12-1794460557-pv26-thread-bitwise-contract.txt)、[測試套件精簡紀錄](docs/journal/2026-11-13-1794502979-pv26-test-consolidation-report.txt)（`v26` 測試由 286 項收斂至 41 項通過，全套 `244 passed, 26 skipped`，當時快照尚未啟動 GB10 正式 `u20`）。

Pv26c／Pv26t 完成紀錄（2026-11-14）：GB10 CUDA 正式 `u20`（`Pv26c` `workers=1` 對 `Pv26t` `workers=4`）與離線完整重播比對已完成，結果為 **`complete_equal`**（三階段結束碼 `0/0/0`，`weights_bitwise_equal=true`、`all_updates_weights_bitwise_equal=true`、`full_trace_equal=true`，兩臂各 `1,346,718` 筆事件零差異；原始 203.2 GiB trace 留存於 GB10 本地 NVMe，`trace_durable_bundle=false`）。此為純執行等價診斷，無強度或未加儀器加速結論。見[結案報告](docs/journal/2026-11-14-1794629266-pv26-u20-completion-report.txt)。

Pv27c／Pv27w：新增 [固定 episode spawn worker 實驗](qrokkun_ai/v27/README.md)，原始 Pv21 u400＋fresh Adam、CPU frozen Sv24 u980，u5 終點權重逐位元比較；速度另報。正式執行與 readiness review 由 parent 負責。

Pv27c／Pv27w 結案（2026-11-14）：兩臂正式完成 5/5 updates（exit 0、WEIGHTPASS），u0..u5 每次 12 個具名張量 raw bits 一致、各 240,606 training frames；實際 spawn worker 工作已確認。收集加 batch 組裝慢 4.8263%、全程慢 1.6837%，沒有加速；單一 seed17 配對，無 full trace／heldout／強度或 promotion 結論。見[完成報告](docs/journal/2026-11-14-1794634360-pv27-cw-u5-completion-report.txt)。上述待執行文字保留為歷史快照。

Pv28c／Pv28m 整集平行加速與可重現基準（2026-11-14）：新增 [v28 模組與操作說明](qrokkun_ai/v28/README.md)、[EGM 概念規格書](concepts_brief.md) 與 [事前合約](docs/journal/2026-11-14-1794642996-pv28-cm-preregistration-contract.txt)。單場對戰全在 CPU 獨立完成並透過長駐 `SharedMemory` 子行程池重用，合併後於確定性 CUDA 整批計算老師標籤與 PPO；支援 `u5／u100／u1000` 六位數恢復檢查點、`--resume` 與終點優先／二分搜尋權重比對（當時快照準備啟動 GB10 實測）。

Pv28c／Pv28m 三階段結案（2026-11-15）：GB10 CUDA 正式 `u5`（`247,989` 幀）、`u100`（`4,997,472` 幀）與 `u1000`（`49,888,272` 幀）全數完成並通過 **`WEIGHTPASS`（0 ULP 差異）**。`Pv28m` 鎖定 10 顆 `3.9 GHz` Cortex-X925 大核後，`u1000` 對戰收集達 **`7,259.4 FPS`（加速 `6.69x`）**、驗證加速 **`7.33x`**、全程總耗時由 `13 小時 49 分` 縮短至 **`2 小時 50 分`（總加速 `4.87x`）**。見[三階段結案報告](docs/journal/2026-11-15-1794714252-pv28-cm-u5-u100-u1000-completion-report.txt)。

- [Pv29c／Pv29m u10、E20 配對預註冊](qrokkun_ai/v29/README.md)：分離逐更新 checkpoint 與 u0/u10 validation，線性比較全部更新、僅 terminal raw-bit verdict；正式 GB10 結果待執行。

Pv29c／Pv29m 結案補充（2026-11-15）：正式 u10/E20 兩臂完成 10/10 updates（complete_equal、exit 0），PRIMARY u10 **WEIGHTPASS**；獨立 u0..u10 每次 12 個具名 actor/critic 張量 raw bits 一致，各 805,265 training frames。完整收集 wall 加速 **8.0187x**、全程 **5.8143x**；單一 seed17，無 full trace／heldout／promotion 或泛化結論。見[完成報告](docs/journal/2026-11-15-1794724028-pv29-cm-u10-completion-report.txt)。上述預註冊 pending 文字保留為當時快照，由本次日期結案補充取代執行狀態。


## 2026-11-15 Pv30 actor／critic CUDA streams 實作

新增 [v30 說明](qrokkun_ai/v30/README.md)：c/m 均使用同一新版 PPO，正式預算 u10/E20/seed17，僅驗證同版本重現性，不要求與 Pv29 位元一致。兩條非預設 CUDA streams、分區梯度 guards、每 minibatch join；CPU 明確 serial。父層預定 c→m 完整配對及額外獨立 fresh-init m u10，新 output 驗證 m/m。CPU 最終 19 passed、1 CUDA skipped；未執行 GPU、正式配對或效能量測，不能宣稱加速或 GPU 重現性。細節與命令見日期 journal。


Pv30c／Pv30m u10 結案補充（2026-11-15）：三臂完成 10/10、exit 0；c/m 與事前規劃的獨立 fresh m1/m2 均 **WEIGHTPASS**，u0..u10 每次 12 個具名張量 raw bits 一致，各 805,265 training frames。同環境重現性達成；多核心 rollout 加速 **8.1498x**、全程 **5.1943x**，但三臂共享同一平行 PPO，**未證實 PPO 加速**；相對歷史 Pv29m，m1/m2 PPO 分別慢 59.04%／52.39%（描述性比較，無因果隔離）。有限 Nsight 探針觀察到 76 對跨分支 kernel 重疊，不能據此宣稱效能提升。見[完成報告](docs/journal/2026-11-15-1794738370-pv30-cm-u10-completion-report.txt)。上述待執行文字保留為日期快照，本次結案補充取代其 pending 執行狀態；無 full trace／heldout／promotion 或跨環境保證。

Pv31m 單流外提特徵與延遲同步 PPO 加速結案（2026-11-15）：新增 [v31 說明](qrokkun_ai/v31/README.md) 與 [設計規格書](docs/designs/pv31_hoisted_single_stream_ppo.md)，取代 `Pv30` 雙 stream／雙執行緒 PPO，改為單流外提無參數 `net.features()` 與老師 `softmax`、延遲 `.item()` 與有限值檢查至期末單次同步、並將主行程固定綁定於單顆 `3.9 GHz` X925 大核（`CPU 5`）。GB10 正式 `u10/E20`（`805,265` frames）直接比對封存 `Pv30c` 達成 **`WEIGHTPASS`（`u0..u10` 全部 12 個具名張量 `0-ULP` 完全一致）**，無須啟動 `Pv31c` 備援；`ppo_s` 由 `Pv30m` 的 `69.02s`（及 `Pv29m` 的 `43.40s`）壓低至 **`15.25s`**（快 **`4.53x`** vs `Pv30m`、**`2.85x`** vs `Pv29m`、**`4.85x`** vs `Pv30c`），全程 `total_s` 降至 **`122.31s`**（較 `Pv30c` 快 **`7.55x`**）。見[事前合約](docs/journal/2026-11-15-1794744069-pv31-m-preregistration-contract.txt)與[結案報告](docs/journal/2026-11-15-1794744574-pv31-m-u10-completion-report.txt)。

### Pv32m — warm-start long-run baseline

[Pv32m](qrokkun_ai/v32/README.md) implements the owner-authorized original Pv21 u400 actor/critic weight-only u1000/E20 baseline on the unchanged Pv31m single-stream backend. Best is selected by integer validation frames; final reports primary best and secondary terminal against original on the previously used Pv25 common 64-seed benchmark. It is a baseline for a future separately authorized initialization comparison; no random arm or training launch is included.


Pv32m warm-start u1000 結案補充（2026-11-16）：正式 u1000/E20/seed17 完成 20000 episodes、83378713 frames，train/final exit0。主要 validation-selected best u120 對 original 的共同基準差 +0.488542 秒，95% 配對 CI 涵蓋 0，尚未證實改善；terminal u1000 為次要結果。此為未來 random-init 比較的 warm-start 對照，並非最低改善門檻；800000..800063 為曾使用窗口，非新 heldout，尚未啟動 random 臂。見[完成報告](docs/journal/2026-11-16-1794763715-pv32-warm-start-u1000-completion-report.txt)。本日期附錄取代先前 pending／未啟動的執行狀態，舊條目與預註冊保留為歷史快照。


## Pv33m：隨機初始化 matched control（實驗用途，不晉升）

本版本以已完成 Pv32m 暖啟動為參考，比較相同「額外」1000 updates、每次 20 episodes 的訓練預算；不宣稱終生預訓練算力相同。來源基底為 `3c33391...`，並非最終 source SHA；封存啟動必須明確提供 40 位 `--source-commit`，不依賴 git。

所有 actor／critic 權重與 bias 均使用 PlayerV21 預設 nn.Linear 初始化，在 CPU `fork_rng(devices=[])` 內固定 seed 17，還原呼叫者 RNG；所有模型建構後重設與 Pv32 相同的訓練 seed 17、permutation seed 27000017。兩個 Adam 全新，u0 實際驗證且可入選。保留 clearance teacher imitation，並非 teacher-free pure PPO。沿用 v31 `cuda_hoisted_single_stream`、feature hoist、deferred sync 與 v32 pool lifecycle；不更動觀測、獎勵、PPO 或架構。Sv24 u980 凍結、stochastic CPU，驗證原始 P lineage 但不載入 P 權重初始化 learner。

每 10 updates 用 600000..600015 驗證，整數 frames 總和嚴格較大才更新 best，同分保留較早者；保存 101 checkpoint／evaluation。無 score floor、early stop、重試或 resume。只有完整正式訓練與 terminal 驗證後才能獨占 claim final。PRIMARY 為 Pv33 selected best 減保存的 Pv32 best u120；SECONDARY 為 terminal u1000 相減。僅新增 Pv33 best 與 terminal 各 64 episodes（兩者相同可重用），不重跑 Pv32 或原始 Pv21。800000..800063 是先前 Pv25／Pv32 已見 common window，非新 heldout。10000 paired bootstrap、seed 17、95% CI 僅描述用途；CI 涵蓋零不構成失敗。保存 u0..1000 曲線、實際 frames 與時間比較，不用 final 重新選模。

固定單一初始化與單一訓練 seed 不能證明初始化普遍優劣，不將速度或強度差異直接歸因於初始化。原始 Pv21 保存分數 70.19765625 秒僅供輔助參考。暖參考為 `20261115-2205-pv32m-warm-start-u1000`，training commit `32745bac06ca422d52598d4039ea47e0b3afff63`；完整固定舊檔雜湊見 `qrokkun_ai/v33/warm-reference.json`，不修改舊產物。可透過 `--warm-reference-dir` 指定 GB10 上相同內容的可攜副本；v32 與 v33 的版本／source fingerprint 本來就不同。

本次僅完成實作與 CPU fixture 驗證；未執行 GPU、CUDA smoke 或正式訓練。獨立測試、一次 fresh source readiness review、部署、CUDA smoke 與正式執行由 parent 處理。


Pv33m random-init u1000 結案補充（2026-11-16）：train／final／supervisor 均 exit 0、complete；完成 20000 episodes、81377765 frames。與保存 Pv32 暖臂比較相同額外 u1000／E20 預算（非相同 frames 或終生預訓練算力）。PRIMARY best u910 減 warm best u120 為 -2.2963541666666667 秒，95% CI [-7.069075520833333, 2.3875130208333326]；SECONDARY terminal 相減為 -4.347395833333334 秒，95% CI [-9.05005859375, 0.6251692708333266]。點估計偏向暖啟動，兩個 CI 均涵蓋 0，未證實暖臂較好，也不證明等價；單一 seed、已見共同 benchmark 限制推論。僅新增隨機 best／terminal 各 64 episodes，暖／Pv21 結果重用保存資料。見[完成報告](docs/journal/2026-11-16-1794797146-pv33-random-init-u1000-completion-report.txt)。本日期結案附錄取代先前 pending／未執行 CUDA smoke、正式訓練或 random 臂之執行狀態；原條目、預註冊與歷史結論保留為當時快照。

- [Pv34m 保守不可能碰撞觀測過濾](qrokkun_ai/v34/README.md)：從 seed17 u0 對照已完成 Pv33m，只過濾 P 子彈候選；正式實驗尚未執行，未有改善結論。


Pv34m 威脅觀測過濾 u1000 結案補充（2026-11-16）：train／final／supervisor 均 exit0、complete；20000 episodes、81274532 frames，與 Pv33 相同額外 u1000/E20 預算（非相同 frames／時間）。PRIMARY best u210 對 Pv33 best u910 差 -1.1083333333333332 秒，95% CI [-5.627656249999999, 3.5167057291666652]；SECONDARY terminal 差 +1.8497395833333337 秒，95% CI [-3.568639322916667, 7.137239583333329]。兩個 CI 均涵蓋零，未證實改善，亦非等價或無效證明。過濾移除約23.4%子彈觀測出現次數，非環境實體子彈；單一 seed、已見共同 benchmark 限制推論。見[完成報告](docs/journal/2026-11-16-1794816495-pv34-threat-filter-u1000-completion-report.txt)。本日期附錄僅取代舊 pending／尚未執行狀態（supersedes execution status only）；原預註冊、歷史條目與結論逐字保留。

### Pv35m input64 implementation (formal not started)

[v35 implementation and parent launch commands](qrokkun_ai/v35/README.md): actor/critic raw input64 with unchanged teacher12/clearance12 and Pv34 filter. Paired seed17 random u0 embedding expands84→344; fresh Adam, unchanged Pv31 backend/Sv24. Saved closed Pv34 best210/terminal1000 are the control; no control rerun or performance claim. Independent parent review/CUDA smoke/formal remain pending.


Pv35m input64 u1000 結案補充（2026-11-17）：完成 1000 updates／20000 episodes／80777784 frames；PRIMARY best u330 common64 71.6138021s vs Pv34 best u210 67.2815104s，候選減對照 +4.3322917s（95% 配對 CI [-1.1203581, +9.7862826]）；SECONDARY terminal +1.8638021s（CI [-2.6112305, +6.3424674]）。兩個 CI 均跨 0，未證實改善或等價；單一 init/train seed17、已見 common64，非新 heldout，無模型晉升。見[完成報告](docs/journal/2026-11-17-1794856288-pv35-input64-u1000-completion-report.txt)。本附錄僅取代舊 pending 執行狀態；歷史條目保留。


### Gv36 integer player — Python only (2026-11-17)

Opt-in `qrokkun_env.gv36.Gv36Env`: signed integer movement counts, canonical
P-position key, cached float32 coordinates, per-axis wall reset, fixed 60 Hz
and immutable P-only snapshot/restore; inherited Gv20 S/bullets and 64-slot
observations. 17 new tests; environment suite 39 passed. See [2026-11-17-1794858266-gv36-integer-player-implementation.txt](docs/journal/2026-11-17-1794858266-gv36-integer-player-implementation.txt).
Owner naming decision supersedes Pv36 death-search-teaching name with **Pv37**;
design unfinished, no AI v36/v37 implementation or training. Gv36 changes rules
and needs a new control before Pv37; no old Pv35 direct causal comparison,
new baseline/control model assignment, or Godot mirror in this task.

Gv36 cardinal normalization (2026-11-17): current Gv36 commits `x1,y1` in
`0..9`: `q,r=divmod(cardinal,10)`, `origin+=17*q`, `cardinal=r`; diagonal
counts stay unchanged. This supersedes only the unbounded cardinal representation.
Algebraic origins may leave the legal rectangle; canonical keys and cached physics
remain unchanged from original Gv36. Valid old snapshots are accepted and normalized
after validation. Pv37 is not implemented.
See [verification](docs/journal/2026-11-17-1794859706-gv36-cardinal-normalization.txt).


Pv37 Gv36 control/search teaching trial infrastructure: `qrokkun_ai/v37/`; matched untrained Pv35 u0, teacher12/clearance12/filter unchanged; fixed auxiliary CE0.1 extra actor step. Trial has no final stage. Formal requires owner confirmation after accepted trial. See `docs/journal/2026-11-17-1794861120-pv37-implementation.txt`.


Pv37 bounded trial 結案（2026-11-17）：Gv36 matched untrained u0、兩臂各 2 updates/E3；search 6 次搜尋、5 條成功路徑、300 幀示範及 2 次額外 actor 更新，僅證明接線，無強度／promotion 結論。見[結果報告](docs/journal/2026-11-17-1794872251-pv37-bounded-trial-results.txt)。本附錄僅取代先前未執行 trial 的狀態，歷史條目保留；正式 1000/E20 control→learning 與完整 final 協定仍待 owner 確認及實作，尚未啟動。

### Owner-authorized Pv37 / Pv38 formal experiment

Future Gv36 control is **Pv37m**; fixed death-search teaching is **Pv38m**. These names supersede future trial-arm naming only; historical Pv37-control/Pv37-search records remain unchanged. The current execution contract is `qrokkun_ai/v38/formal-contract.json`. Standalone train/final commands, sequential pair layout, fixed reference-window comparison and nonformal smoke are documented in [v38 workflow](qrokkun_ai/v38/README.md). Formal launch is owner-authorized; implementation author has not launched training or evaluation.

Formal records: [implementation](docs/journal/2026-11-17-1794873702-pv37-pv38-implementation.txt), [preregistration](docs/journal/2026-11-17-1794873702-pv37-pv38-prereg.txt).

Pv37／Pv38 正式來源鎖定（建立時 planned／not started）：[PREREG 與固定啟動命令](docs/journal/2026-11-17-1794875161-pv37-pv38-formal-source-lock.txt)。


Pv37／Pv38 正式死亡搜尋教學結案（2026-11-17）：四階段皆 exit0，各1000 updates／20000 episodes。PRIMARY BEST（Pv37 u160 vs Pv38 u190）候選減對照 −0.12421875 s，95% CI [−4.999225260416666, 4.743522135416663]；SECONDARY terminal −0.8052083333333335 s，CI [−5.0886458333333335, 3.6456640624999985]。局部搜尋成功率85.1548%，但單一 seed17、已見 common64 未證實純網路強度改善或等價；不含 final 的 train elapsed 增加約36.74%。見[完成報告](docs/journal/2026-11-17-1794911352-pv37-pv38-death-search-completion-report.txt)。本附錄僅取代舊 formal pending／尚未開始狀態，保留全部歷史報告與實驗來源；無自動後續訓練授權。

Pv38 [示範轉移診斷](docs/journal/2026-11-17-1794922844-pv38-demonstration-transfer-diagnostic.txt)：抽樣單步 CE 小降、固定路徑逃生 6/12→8/12；不隔離 aux 因果效果，正式強度結論不變。

Pv38 [離線 aux 預算診斷](docs/journal/2026-11-17-1794924868-pv38-offline-aux-budget-diagnostic.txt)：額外 32 步降低封包 CE，但局部逃生 8/12→7/12，尚未顯示預算增加有益；非正式新版本。

Pv38 夜間研究附錄（2026-11-18）：[教學診斷 phases 1～5 結案](docs/journal/2026-11-18-1794945415-pv38-overnight-teaching-diagnostics.txt)。集合擬合未得淨局部收益；student-visited set32 局部 9/12，但已見整集均差 −11.9146s；修正解析 teacher 控制器 +15.4740s（95% CI [6.8264, 24.8482]），不代表 NN 改善。phase6 另行進行、結果未就緒；非新官方模型版本，歷史結論保留。


Pv38 研究完成附錄（2026-11-18）：[phase6 暖啟動配對 NN teacher-target 適應](docs/journal/2026-11-18-1794948671-pv38-matched-teacher-nn-adaptation.txt)。兩臂各100 updates／2000 episodes；terminal100 已見 common64 候選減對照 −0.313020833s，95% CI [−4.662194010, 3.998476563]，未證實改善，亦不證明等價，不採用或晉升。計算產物與閉合已驗證，主程序退出碼未知（null）；不宣稱 trainer exit0。此日期附錄僅取代舊 phase6 進行中狀態，舊 phases1～5 報告與條目保留為歷史快照；phase7 診斷待完成，無其結果。

Pv38 研究附錄（2026-11-18）：[phase7 緊急目標曝露診斷](docs/journal/2026-11-18-1794950249-pv38-urgent-target-exposure.txt)。首次 rollout 僅20/85836（0.02330024698%）改動；關鍵 argmax 擬合仍弱，非因果或強度證明。phase6 −0.3130s、CI跨零結論保留；此條僅取代 phase7 待完成狀態。phase8 另行執行中、結果未就緒，無新版本或晉升。

Pv38 phase8 結案（2026-11-18）：[緊急 teacher 權重100倍完成報告](docs/journal/2026-11-18-1794960787-pv38-urgent-weight-completion.txt)。100 updates／2000 episodes；terminal100 已見 common64 候選69.6955729167s vs 重用未加權對照71.7296875s，差−2.0341145833s、95% CI [−7.2286458333, 3.2496419271]，未證實改善或等價，不晉升。05:39:28 HKT 計算完成、phase8 exit0；08時段完成獨立驗證及本次文件結案，僅取代舊 phase8 pending 狀態。舊 STOP、phase6 UNKNOWN exit 與全部歷史報告保留；H1 特徵僅為未實作假說。

Pv38 H1 非正式表徵研究結案（2026-11-18）：[加性18維完成報告](docs/journal/2026-11-18-1794964970-pv38-h1-additive-representation.txt)。100 updates／2000 episodes／8502308幀；terminal100 已見common64差+0.2989583333s，95% CI [-5.1351822917, 5.7834830729]，未證實整局收益或等價，不晉升、未指派Pv39；局部一例改善非泛化證明。僅取代H1未實作狀態，保留全部歷史結論。

Pv38 初始 teacher-only 梯度診斷（2026-11-18）：[首批機制紀錄](docs/journal/2026-11-18-1794966928-pv38-initial-teacher-gradient-audit.txt)。85836狀態中20緊急；legacy／零H1全actor緊急加權範數比1.1252%／1.09763%，cos +0.073586／+0.062523；共同舊梯度精確相同，新增H1區塊僅弱負向。非訓練、非PPO抵消或收益證明；歷史H1整局CI跨零結論保留，無Pv39或晉升。

Pv39 planned／formal NOT STARTED（2026-11-18）：[hard-start40＋E40 預註冊](docs/journal/2026-11-18-1794984309-pv39-hard-start40-preregistration.txt)。沿用P35／Pv38架構與同一未訓練u0、fresh both Adam；固定1000 updates×40，正常難度BEST為PRIMARY、terminal1000為SECONDARY，對應舊正式Pv38已見64配對CI。工程gates已完成；整套介入不隔離難度與batch size，無強度或晉升結論。須先提交本預註冊才正式計算，歷史結論保留。

Pv39 正式完成（2026-11-18）：[hard-start40＋E40結案](docs/journal/2026-11-18-1795011071-pv39-hard-start40-results.txt)。1000 updates／40000 episodes／75526395幀，22:03:36 HKT完成，端到端7.1935612078小時；PRIMARY BEST790 vs原Pv38 BEST190差+0.66875s，95% CI [-4.67501953125, 6.232298177083333]；SECONDARY terminal1000差−1.73203125s，CI [-6.7480078125, 3.2167447916666663]。兩CI跨零，未證實正常難度改善或等價，不晉升、不依final換BEST；整套介入與算力未匹配、單seed17及已見64限制保留。僅取代planned／formal NOT STARTED現況，原預註冊條目與歷史陰性結論保留。

Pv40／Pv41 PLANNED／FORMAL NOT STARTED（2026-11-19）：[正常難度 teacher-free PPO 預註冊](docs/journal/2026-11-19-1795022860-pv40-pv41-teacher-free-ppo-preregistration.txt)。沿原 Pv37m 未訓練u0、fresh both Adam、1000/E20；Pv40=0.3 PPO−0.005 entropy，Pv41=1 PPO−0.005 entropy。PRIMARY各自BEST vs舊Pv37 BEST160，SECONDARY terminal1000；已見64配對CI、單seed17限制保留。Pv40為匹配teacher移除消融，Pv41另改PPO相對entropy；無正式結果或晉升。須先提交預註冊並核對gates再啟動固定有界序列；全部歷史條目保留。


Pv40／Pv41 正式完成（2026-11-19）：[teacher-free PPO 結案](docs/journal/2026-11-19-1795029991-pv40-pv41-teacher-free-ppo-results.txt)。各1000 updates／20000 episodes，03:20:38 HKT全序列exit0；PRIMARY對舊Pv37 BEST160（69.965625s），Pv40 BEST980＝26.0432291667s、差−43.9223958333s、95% CI [−47.6526888021, −40.1803776042]；Pv41 BEST590＝26.1018229167s、差−43.8638020833s、CI [−47.4823307292, −40.1506901042]，兩CI完全為負。terminal差分別−46.9861979167s／−48.5338541667s，CI亦完全負；跨臂BEST差+0.05859375s與terminal差−1.54765625s的CI皆跨0，未證實係數增益或等價。此窗口／預算下teacher提供 substantial benefit；Pv40為移除消融，Pv41另改PPO係數。單training seed17、已見64、frames／steps與算力未精確匹配；policy確有學習，不推論teacher普遍必要。僅取代PLANNED／FORMAL NOT STARTED現況，保留預註冊歷史；不晉升或自動開後續實驗。


原始 teacher validation16 DIAGNOSTIC（2026-11-19）：[結果紀錄](docs/journal/2026-11-19-1795045804-original-teacher-validation16.txt)。無 Player NN 的原始硬目標控制器平均64.3572916667秒，death16／censor0；S仍為凍結 stochastic Sv24u980。同窗口舊Pv37 BEST u160為77.6885416667秒，但BEST在此窗口選出，僅作描述性參考；非新Pv版本、訓練或heldout64結果，既有NN消融紀錄保留。


Pv42 PLANNED／FORMAL NOT STARTED（2026-11-19）：[Pv37 BEST NN teacher 預註冊](docs/journal/2026-11-19-1795048317-pv42-pv37best-nn-teacher-preregistration.txt)。以凍結 Pv37 BEST160 actor T1 取代原運動學 teacher，0.65 hard＋0.35 soft CE；沿原未訓練u0、fresh雙Adam、固定1000/E20。PRIMARY selected BEST vs舊Pv37 BEST160，SECONDARY terminal1000；Pv40僅保存結果的描述性參照。既有runtime gates verified=true，非正式完成；單seed17、已見64與算力未匹配限制保留。正式啟動前須提交預註冊並滿足全部gates；16小時為安全上限，無收益或晉升結論，歷史條目保留。


Pv42 正式完成（2026-11-19）：[Pv37 BEST NN teacher 替換結案](docs/journal/2026-11-19-1795063642-pv42-pv37best-nn-teacher-results.txt)。1000 updates／20000 episodes／80196731幀，12:42:54 HKT完成，train與final exit0；學生沿未訓練u0、fresh雙Adam，非teacher warmstart。PRIMARY BEST530＝71.2322916667s vs舊Pv37 BEST160＝69.965625s，差+1.2666666667s、95% CI [−2.99895833333, 5.40703776042]；SECONDARY terminal1000差−2.60286458333s、CI [−7.42483072917, 2.20083984375]。兩CI跨零，未證實改善或惡化，亦不證明等價或教師上限，不晉升、不依final改選terminal。預註冊Pv40對應角色描述性差BEST +45.1890625s、CI [40.8291471354, 49.6227083333]；terminal +44.3833333333s、CI [39.95037109375, 48.9482291667]，均明確為正，主要舊teacher對照仍未證實收益。單seed17、已見64、frames／steps／compute未匹配；工程完整成功非科學增益，不推論NN teacher普遍失敗。僅取代PLANNED／FORMAL NOT STARTED現況，全部預註冊與歷史保留；無新研究或後繼模型啟動。


Pv43 PLANNED／FORMAL NOT STARTED（2026-11-19）：[Pv40 BEST NN teacher 預註冊](docs/journal/2026-11-19-1795069671-pv43-pv40best-nn-teacher-preregistration.txt)。凍結 Pv40 BEST980 actor，T1、0.65 hard＋0.35 soft CE；學生原未訓練u0、fresh雙Adam，固定1000 updates／20000 episodes／CPU10 workers。PRIMARY selected BEST vs保存Pv40 BEST980，SECONDARY terminal1000 vs保存Pv40 terminal1000；單seed17、已見64，非等生命週期算力比較。整體runtime gates REQUIRED／pending；全部gates與本地預註冊commit須在正式啟動前完成，16小時僅安全上限。無正式收益或晉升結論，歷史內容保留。


Pv43 正式完成（2026-11-19）：[Pv40 BEST NN teacher 結案](docs/journal/2026-11-19-1795074866-pv43-pv40best-nn-teacher-results.txt)。1000 updates／20000 episodes／26858131幀，15:49:20 HKT完成，train與final exit0。PRIMARY BEST770＝26.3265625s vs teacher／Pv40 BEST980＝26.0432291666667s，差+0.283333333333s、95% CI [−2.6222265625, 3.189427083333332]；SECONDARY terminal1000＝26.09375s vs舊23.7364583333333s，差+2.357291666666667s、CI [−0.2849348958333331, 4.9721419270833325]。兩CI跨0，未證實改善、惡化或等價，不晉升、不依final改選。原未訓練u0、fresh雙Adam、凍結Pv40 BEST980 actor labels；學生接近較弱教師不證明普遍教師上限或因果機制。單training seed17／已見64描述性CI；僅匹配學生episodes／updates，frames／steps／總算力及教師既往19600 episodes成本未匹配。工程完整完成非科學收益；僅取代PLANNED／FORMAL NOT STARTED現況，全部預註冊與歷史結論保留，無後續實驗或自動晉升。


Pv44 PLANNED／FORMAL NOT STARTED（2026-12-01）：[暖啟動 Pv37 BEST Actor＋迭代式 Critic Warmup＋短視窗 KL-PPO 預註冊](docs/journal/2026-12-01-1796122960-pv44-warmstart-short-horizon-kl-ppo-preregistration.txt)與[設計規格書](docs/designs/pv44_warmstart_short_horizon_kl_ppo.md)。整合性「解放 RL」組合實驗：Actor 暖啟動自 `Pv37 BEST u160`、Critic 自 `random_player()` seed17 全新初始化，移除全部 teacher CE（`dagger=0`），改以 `gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2` 先執行 `W=20` 迭代式凍結 Actor Critic Warmup（`80000..80399`，每輪同步 CPU pool），再以 `1.0 PPO + 0.02 KL(pi || pi_ref) - 0.005 entropy`（`actor_lr=1e-4`）執行 `U=1000 / E20`（`100000..119999`）。PRIMARY 嚴格於 RL 更新後 `u ∈ {10..1000}` 選 BEST 對照保存 `Pv37 BEST u160`，SECONDARY 為 `terminal u1000`；待 GB10 CUDA smoke 與正式啟動，歷史條目保留。


Pv44 正式完成（2026-12-01）：[暖啟動＋Critic Warmup＋短視窗 KL-PPO 結案](docs/journal/2026-12-01-1796135926-pv44-warmstart-short-horizon-kl-ppo-results.txt)。完成 `W=20`（1,625,757 frames, `actor_steps=0`, `EV` 升至 `+0.661`）＋ `U=1000 / E20`（68,242,234 frames），`train`/`final`/`supervise` 均 `exit 0`（3h29m）。`PRIMARY BEST u950 = 66.2872s` vs 舊 `Pv37 BEST u160 = 69.9656s`（差 **`−3.6784s`**，95% CI **`[−7.6419, +0.3296]`**，未證實改善）；`SECONDARY terminal u1000 = 64.6047s` vs 舊 `70.7227s`（差 **`−6.1180s`**，95% CI **`[−11.1203, −1.1286]`**）。策略確已脫離老師探索（`ref_agreement` 降至 `73.9%`、`EV +0.56..+0.71`）且未崩盤至 26s，但仍未能超越 `Pv37 BEST`；不晉升，歷史條目保留。


Pv45 PLANNED／FORMAL NOT STARTED（2026-12-02）：[純存活 Hazard 獎勵＋零 Entropy 逆向 KL-PPO（分支 A）預註冊](docs/journal/2026-12-02-1796143546-pv45-pure-hazard-zero-entropy-kl-ppo-preregistration.txt)與[設計規格書](docs/designs/pv45_pure_hazard_zero_entropy_kl_ppo.md)。承續 `Pv44` 暖啟動與 `W=20` Critic Warmup＋`U=1000/E20` 短視窗逆向 KL-PPO，僅變更兩項分支 A 因子：`entropy_coef = 0.0` 與 `distance_shaping_coef = 0.0`（純存活 `DT` 減真死亡 `-5.0`）。PRIMARY 嚴格於 RL 更新後 `u ∈ {10..1000}` 選 BEST 對照保存 `Pv37 BEST u160`，SECONDARY 為 `terminal u1000`；待 GB10 CUDA smoke 與正式啟動，歷史條目保留。


Pv45 正式完成（2026-12-02）：[純存活 Hazard 獎勵＋零 Entropy 逆向 KL-PPO（分支 A）結案](docs/journal/2026-12-02-1796156457-pv45-pure-hazard-zero-entropy-kl-ppo-results.txt)。完成 `W=20`（`actor_steps=0`, `EV +0.609`）＋ `U=1000 / E20`（68,980,730 frames），`train`/`final`/`supervise` 均 `exit 0`（3h30m）。`PRIMARY BEST u890 = 64.3961s` vs 舊 `Pv37 BEST u160 = 69.9656s`（差 **`−5.5695s`**，95% CI **`[−10.4816, −0.7557]`**）；`SECONDARY terminal u1000 = 67.0440s` vs 舊 `70.7227s`（差 **`−3.6786s`**，95% CI **`[−8.2487, +0.8751]`**）。零 entropy 確實完全消除 `Pv44` 的 entropy 膨脹（全程平穩於 `0.95–1.01`），但初期掉分與 ~64–67s 天花板仍在；不晉升，歷史條目保留。


Pv46 PLANNED／FORMAL NOT STARTED（2026-12-02）：[Set-Attention 多時域純 NN（PlayerV46）＋106s 階層轉折老師（分支 B）預註冊](docs/journal/2026-12-02-1796192444-pv46-set-attention-turn-escape-dagger-ppo-preregistration.txt)與[設計規格書](docs/designs/pv46_set_attention_turn_escape_dagger_ppo.md)。全新置換不變 64 子彈 Set/Attention＋多時域 `H1/H3/H6/H12` 共享動作評分純 NN `PlayerV46` 搭配純觀測 106.33s 階層轉折逃生老師、5x 高危加權 DAgger 與短視窗純 Hazard 輔助 PPO，從零訓練 `U=1000 / E20`（`seed=17`），推論 100% 純 NN 對照保存 `Pv37 BEST u160` 與 `terminal u1000`；待 GB10 CUDA smoke 與正式啟動，歷史條目保留。


Pv46 正式完成（2026-12-02）：[Set-Attention 多時域純 NN（PlayerV46）＋106s 階層轉折老師（分支 B）結案](docs/journal/2026-12-02-1796214292-pv46-set-attention-turn-escape-dagger-ppo-results.txt)。完成 `U=1000 / E20`（104,284,445 frames，5h59m，`exit 0`）。純 NN `argmax` 推論大幅突破 70s 天花板：**`PRIMARY BEST u460 = 100.9174s`**（`18/64` 撐滿 120s）vs 舊 `Pv37 BEST u160 = 69.9656s`（差 **`+30.9518s`**，95% CI **`[+26.2385, +35.6352]`**，62 勝 / 2 負）；**`SECONDARY terminal u1000 = 99.1424s`**（`19/64` 撐滿 120s）vs 舊 `70.7227s`（差 **`+28.4198s`**，95% CI **`[+22.9919, +33.8290]`**）。待擁有者決定是否晉升或做 fresh held-out 確認，歷史條目保留。


Pv47 PLANNED／FORMAL NOT STARTED（2026-12-02）：[舊 PlayerV35＋完整 Pv46 新老師配方預註冊](docs/journal/2026-12-02-1796220892-pv47-v35-new-teacher-preregistration.txt)。保留未過濾 raw64、精確 v46 階層老師、全 update 正規化5x高危 DAgger及短視窗純 Hazard 輔助 PPO；學生替換為 hidden472／input344 舊架構與 H12 top12 特徵、原未訓練零嵌入 u0、fresh雙Adam。固定1000 updates／20000 episodes，PRIMARY對保存Pv46 BEST460（100.9174479167秒），SECONDARY對保存terminal1000（99.1424479167秒）；單seed17／已見64描述性paired CI，不設非劣性門檻、CI跨0不證明等價。部署104來源／218控制pins已有驗證，runtime gates仍REQUIRED／pending；正式前須完成gates及預註冊提交。無正式結果或晉升，全部歷史保留，NO_PUSH。


Pv47 正式完成（2026-12-03）：[舊 PlayerV35＋完整 Pv46 新老師配方結案](docs/journal/2026-12-03-1796232342-pv47-v35-new-teacher-results.txt)。完成1000 updates／20000 episodes／62499270 frames，普通actor／critic各490312 steps，train／final／supervisor exit0。PRIMARY BEST u880＝65.80286458333333s vs保存Pv46 BEST u460＝100.91744791666666s，差−35.11458333333333s、95% CI [−40.5601171875, −29.6219921875]；SECONDARY terminal1000＝63.11302083333333s vs99.14244791666667s，差−36.02942708333334s、CI [−41.69966145833334, −30.41086588541667]。兩區間全負，此配方／seed17／固定預算／已見64窗口下明確較差；從u0有學習但未保存Pv46能力，不依final改選、不晉升。比較包含舊NN、H12特徵及歷史未訓練初始化，不能單獨歸因attention或推論所有seed／預算下舊模型不可能成功；與Pv46的104284445 frames未匹配，較短耗時不證明backend加速。僅取代PLANNED／FORMAL NOT STARTED現況，預註冊與歷史完整保留；本次僅文件，無新計算或後繼研究，NO_PUSH。
