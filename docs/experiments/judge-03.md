# Judge 03: judge を採用基準に合わせる（2026-11-28）

採用基準（`docs/acceptance.md`）を書いたので、judge の指示文と動作ごとの説明（`[judge.criteria]`）をその基準に合わせて書き直した。Judge 02 で多かった誤り（煙・尻尾・きらめきの良いものを落とす、描かれていないまばたきを通す）を減らすのがねらい。合わせて、差分の段を文で渡すこと（`{changes}`）と、大きいモデル（Qwen3.5-27B）を試した。指示文は Judge 01 の 101 件と heldout-01 の 44 件を見ながら書いたので、その後に作った新しい題材の heldout-02 で測り直した。

## 条件

- 版（新しい 4 版は `configs/judge-03/`）。v1 だけ差分の段がなく、指示文と画像の両方が違う

  | 版 | モデル | 差分の段 | 指示文 | `{changes}` |
  |---|---|---|---|---|
  | diff-sil（Judge 01 からの既定） | 9B | `silhouette` | Judge 01 | なし |
  | v1（比較用） | 9B | `none` | Judge 01 の v1 | なし |
  | std | 9B | `silhouette` | 採用基準に合わせたもの | なし |
  | std-text | 9B | `silhouette` | 同上 | あり |
  | std-27b | 27B int8 | `silhouette` | 同上 | なし |
  | std-text-27b | 27B int8 | `silhouette` | 同上 | あり |

- 新しい指示文（std）の主な変更
  - 動いてよいのは動作をする部分だけで、それ以外は元絵の形と色を保つ、と先に書く
  - `motion_matches` の false の例に「全体が明るくなる・色が変わる」「全体が動く・回る」と、まばたきで「最後のコマの目が元絵と同じに戻らない」を加える
  - `drawing_kept` で、動く部分自身は形・明るさ・濃さが大きく変わってよいが、色（黄色い炎が赤にならない）と上の模様（旗の紋章・ドクロ・輪郭）は保つ、と書く。動く部分との境の 1〜2 画素は許す
  - 動作ごとの説明も同じ方針で書き直した（煙は煙突のすぐ上を覆ってよい、泡は液面と栓が変わらない、きらめきは全体が明るくならない、など）
- `{changes}`: 差分の段を文にしたもの（`judge.describe_changes`）。元絵の描画画素数と、コマごとに元絵と違う画素の数・割合・行と列の範囲・元絵の形の外にある数。行と列は左上を 1 とする番号だが、文の中ではその数え方を説明していない（直すと記録済みの std-text の判定と `request_id` が変わるので、次に文を変えるときに合わせて入れる）
- 27B: `Qwen/Qwen3.5-27B`（rev `81a287c…`）。bf16 では A100 40 GB に載らないので bitsandbytes の 8 bit で読んだ（`judge.quantization = "int8"`）
- 評価のサンプル（ラベルはどれも Claude、`reviewer: claude`。unsure は除く）
  - Judge 01: Pilot 03/04・Tiling 01 の 101 件（label accept 58）
  - heldout-01: Judge 02 の 44 件（label accept 21）
  - **heldout-02**: 新しく作った 47 件のうち 43 件（label accept 14）。`configs/judge-heldout-02.toml`。動作は同じ 8 種、題材は上の 2 つで使っていない 24 種（各動作 3 題材 × 2 スプライト = 48 本）

    | 動作 | 題材 |
    |---|---|
    | flicker | lantern, candelabra, campfire |
    | steam | kettle, mug of cocoa, bowl of beef stew |
    | smoke | log cabin, blacksmith forge, smelting furnace |
    | bubble | stock pot, test tube, potion bottle |
    | sparkle | sapphire, amethyst, topaz |
    | flutter | pennant flag, signal flag, war banner |
    | blink | brown bear, field mouse, robin bird |
    | wag | bulldog, golden retriever, husky |

    生成は heldout-01 と同じ（A14B + Lightning、常駐、25 コマ、Colab A100）で 48 本すべて成功。機械判定は candidate 20 / flagged 27 / reject 1。judge が見る 47 件に、**judge を走らせる前に**ラベルを付けた（Judge 02 と同じ方法、元絵 + 6 コマの静止画。`review.jsonl` の sha1 `50618f3…` を judge の前後で確認）。accept 14 / reject 29 / unsure 4
- judge の 1 件の時間（中央値）: 9B 約 4 s（A100）、27B int8 約 39 s（A100）

## 結果

適合率 / 再現率（「機械 ∧ judge」は機械判定 candidate かつ judge accept）。

| 版 | Judge 01（101） judge 単独 | heldout-01（44） judge 単独 | **heldout-02（43） judge 単独** | Judge 01 機械 ∧ judge | heldout-01 機械 ∧ judge | **heldout-02 機械 ∧ judge** |
|---|---|---|---|---|---|---|
| 機械判定だけ | — | — | — | 83% / 93% | 58% / 67% | 41% / 50% |
| diff-sil（旧既定） | 82% / 88% | 55% / 52% | 47% / 64% | 98% / 81% | 77% / 48% | 57% / 29% |
| v1 | 63% / 100% | 53% / 95% | 37% / 100% | 87% / 93% | 67% / 67% | 54% / 50% |
| std | 91% / 72% | 75% / 71% | 50% / 43% | 93% / 69% | 86% / 57% | 75% / 21% |
| **std-text** | 85% / 79% | 68% / 71% | **56% / 64%** | 96% / 74% | 75% / 57% | **88% / 50%** |
| std-27b | 64% / 95% | 61% / 90% | 40% / 89%（28 件） | 83% / 90% | 74% / 67% | 62% / 56%（28 件） |
| std-text-27b | 65% / 95% | 59% / 95% | — | 83% / 90% | 74% / 67% | — |

heldout-02 の 27B は Colab のセッションが途中で切れ、std-27b は 47 件中 28 件（評価対象 43 件のうち 28 件）、std-text-27b は 0 件で止まった。

heldout-02 での動作ごとの judge 単独の正解数（/ 本数）:

| 動作 | 本数 | label accept | diff-sil | v1 | std | std-text |
|---|---|---|---|---|---|---|
| blink | 6 | 0 | 1 | 0 | 6 | 6 |
| bubble | 5 | 1 | 4 | 4 | 4 | 5 |
| flicker | 6 | 4 | 5 | 4 | 4 | 3 |
| flutter | 5 | 1 | 4 | 1 | 4 | 3 |
| smoke | 5 | 0 | 5 | 0 | 3 | 4 |
| sparkle | 4 | 2 | 2 | 3 | 2 | 3 |
| steam | 6 | 3 | 5 | 4 | 4 | 4 |
| wag | 6 | 3 | 2 | 3 | 2 | 3 |

std-text が heldout-02 で間違えた 12 件:

- 使えるものを落とした 5 件: やかんの湯気 2 件（「取っ手のちらつき」「やかんの外の白い形」と答えた）、燭台の炎（「燭台全体の形と色が変わる」）、ペナントの旗（「布の画素が増減するので元絵を保っていない」）、トパーズのきらめき（「中央が大きく明るくなる」）
- 使えないものを通した 7 件: 尻尾振り 3 件（首輪の色が変わる、舌が消える、尻尾がなくスカーフの端が動く）、炎 2 件（火のないランタンに炎が出る、焚き火の横のきらめきが消える）、ペナントの旗（十字の紋章と燕尾の形が変わる）、鍛冶場の煙（緑と灰色の塊）

## わかったこと

ラベルは Claude、サンプルは 1 セット 43〜101 件・シード各 1。

1. **heldout-02 では std-text が最もよかった。** judge 単独で 56% / 64%、機械 ∧ judge で 88% / 50%（通した 8 件のうち使えないものは 1 件）。旧既定の diff-sil は 47% / 64%、機械 ∧ judge 57% / 29% だった。ただし heldout-02 は label accept が 14 件しかなく、1 件で再現率が 7 ポイント動く
2. **指示文を基準に合わせると、まばたきの誤りがなくなった。** heldout-02 のまばたき 6 件（どれも使えない）を、diff-sil は 1 件、v1 は 0 件しか落とせなかったが、std と std-text は 6 件とも落とした。「最後のコマの目が元絵と同じに戻るか」を問うたことが効いたと考えている（指示文の他の変更と分けては測っていない）
3. **`{changes}` の効果はセットによって違う。** std と std-text を比べると、heldout-01 では std がやや良く、Judge 01 と heldout-02 では std-text が良い（heldout-02 の機械 ∧ judge の再現率 21% → 50%）。std は heldout-02 で通す数が少なすぎた（43 件中 12 件）。3 セットを合わせると std-text のほうが釣り合いがよい
4. **27B は 9B より甘い。** 同じ指示文で、27B は judge 単独の再現率が 89〜95% と高いが、適合率は 9B の同じ指示文の版より低い（std 対 std-27b で Judge 01 91% 対 64%、heldout-01 75% 対 61%。std-text 対 std-text-27b で Judge 01 85% 対 65%、heldout-01 68% 対 59%。差は 9〜27 ポイント。heldout-02 の std-27b は 28 件だけなので、43 件の std とは比べていない）。指示文の「厳しく判定する」が効かず、ほとんどを accept する点で v1 に近い。1 件の時間も約 10 倍かかる。今の指示文のままでは 27B に替える理由はない
5. **残る誤りは小さい部品と、湯気・炎の形の読み違い。** 首輪・舌・横のきらめきのように小さな部品の変化を見逃し、元絵にない炎（火のないランタン）を「炎のゆらぎ」として通す。逆に、やかんの湯気・燭台の炎は、動く部分が元絵の形の外に出ることを「元絵が変わった」と読んで落とした
6. **機械判定だけの精度は heldout-02 でさらに低い。** 適合率は Judge 01 83% → heldout-01 58% → heldout-02 41%。heldout-02 は使えるものの割合も低い（14/43）。judge を組み合わせても、通したもののうち使えるものは heldout-02 で 88%（7/8）、使えるもの 14 件のうち拾えたのは 7 件

## 既定の変更

`configs/judge.toml` を std-text と同じ内容にした（同じ `request_id` になる）。旧既定は `configs/judge-ab/diff-sil.toml` で、記録済みの判定と同じ `request_id` になる。コードの既定（設定に指示文を書かないときの `judge.DEFAULT_INSTRUCTIONS`・`DEFAULT_CRITERIA`）は、記録済みの判定の `request_id` を変えないように diff-sil のまま残した。

## 注意

- 指示文は Judge 01 と heldout-01 を見ながら書いたので、その 2 セットの std / std-text の数字は楽観的でありうる。指示文を書いた後に作ったのは heldout-02 だけ
- ラベルは Claude（AI）。担当者が Judge 01/02 のラベルをおおむね正しいとしたもの（`docs/acceptance.md`）と同じ方法で付けたが、heldout-02 のラベルは人が確認していない
- heldout-02 は動作ごとに 4〜6 件で、動作別の数字は目安にすぎない
- 27B の heldout-02 は途中までで、std-text-27b の値はない。27B は Judge 01 と heldout-01 の 145 件では、すでに 9B より適合率が低かった

## 次の候補

- 尻尾振りは judge でも機械判定でも誤りが多いので、目視に回すか、尻尾の付近だけを拡大して見せる
- 湯気・炎で、動く部分が元絵の形の外に出ることを落とさないように、`{changes}` で「形の外の変化」を「動く部分が出てよい側（上）」と分けて伝える
- 機械判定のしきい値（`identity_drift` など）を採用基準に合わせて見直す。heldout-02 では機械判定の通した 17 件のうち 10 件が使えなかった

## 再現

```sh
uv run python scripts/judge_agreement.py configs/judge.toml work/heldout-02 --reviewer claude
uv run python scripts/judge_agreement.py configs/judge.toml \
  work/pilot-03 work/pilot-04 work/tile-1 work/tile-2-members work/tile-8-members --reviewer claude
uv run python scripts/judge_agreement.py configs/judge.toml work/heldout-01 --reviewer claude
```

他の版は `configs/judge-03/*.toml`、旧既定は `configs/judge-ab/diff-sil.toml`、v1 は `configs/judge-ab/v1.toml`。

生成と判定（Colab）:

```sh
uv run dotkoma prepare configs/judge-heldout-02.toml
python scripts/colab_pilot.py work/heldout-02   # A100（常駐は設定の generation.offload）
uv run dotkoma finalize configs/judge-heldout-02.toml
python scripts/colab_pilot.py work/heldout-02 --stage judge --judge-config configs/judge.toml
```
