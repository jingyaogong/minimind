# MiniMind 自學講義

從零基礎到能讀懂、改寫、訓練 MiniMind 的一套講義，共 5 章 15 課。每一課是一份教科書式的講義：先講問題與動機、再用白話＋比喻＋小數字手算建立直覺、接著給出公式與推導（推導框）、介紹這個領域的演進與重要論文（歷史框），最後把每一條原理對應到 MiniMind 的程式碼行號，並附習題與延伸閱讀。每一課包含：

| 檔案 | 內容 |
|---|---|
| `lecture.pdf` | 講義（原始檔 `lecture.tex`） |
| `lab.ipynb` | 練習，可直接上傳到 Google Colab 執行，`# TODO` 處由你填寫 |
| `solution.ipynb` | 解答，已執行過、附輸出 |

建議流程：讀講義 → 跑「搭配教材」（若講義有列）→ 做 lab → 對 solution。所有 lab 都能在 CPU 上跑完（最長的約 2 分鐘）；用 Colab 時會自動下載本 repo。

## 第 0 章：基礎（PyTorch 與 Transformer）

| 課 | 主題 | 對應 MiniMind | 預估時間 |
|---|---|---|---|
| [01](00-foundations/01-tensor) | Tensor 張量 | `RMSNorm`、Attention 的 shape 操作 | 3–4 小時 |
| [02](00-foundations/02-autograd) | 自動微分與梯度下降 | 梯度累積、梯度裁剪、學習率排程 | 3–4 小時 |
| [03](00-foundations/03-training-loop) | nn.Module 與訓練迴圈 | `FeedForward`、`PretrainDataset`、`train_pretrain.py` 主迴圈 | 4 小時 |
| [04](00-foundations/04-tokenizer-embedding) | Tokenizer 與 Embedding | tokenizer、`embed_tokens`、loss 的錯位與 -100 | 4 小時 |
| [05](00-foundations/05-mini-gpt) | Transformer 與 GPT | self-attention 的推導、多頭、殘差、Norm、FFN；`Attention`、`MiniMindBlock` | 10–12 小時 |

## 第 1 章：跑起來

| 課 | 主題 | 對應 MiniMind | 預估時間 |
|---|---|---|---|
| [06](01-run-minimind/06-inference) | 讓 MiniMind 開口說話 | `eval_llm.py`、對話模板、`generate`、KV cache；與 Qwen3 的等價性 | 4 小時 |

## 第 2 章：讀懂模型

| 課 | 主題 | 對應 MiniMind | 預估時間 |
|---|---|---|---|
| [07](02-model/07-rope) | 位置編碼與 RoPE | 位置編碼家族、RoPE 推導、PI／NTK／YaRN；`precompute_freqs_cis`、`apply_rotary_pos_emb` | 6–8 小時 |
| [08](02-model/08-attention) | 讓 Attention 又快又省 | KV cache、MQA／GQA／MLA、QK-Norm、online softmax 與 FlashAttention | 6–8 小時 |
| [09](02-model/09-moe) | 混合專家模型（MoE） | 條件計算、路由、負載平衡、直通估計；`MOEFeedForward` | 6–8 小時 |

## 第 3 章：訓練

| 課 | 主題 | 對應 MiniMind | 預估時間 |
|---|---|---|---|
| [10](03-training/10-pretrain) | 預訓練 | 資料、scaling law（Chinchilla 推導）、混合精度、DDP／ZeRO、成本估算；`train_pretrain.py` | 8–10 小時 |
| [11](03-training/11-sft) | SFT 監督式微調 | 條件機率與 loss mask、指令微調的演進、SFT 的極限；`SFTDataset` | 6–8 小時 |

## 第 4 章：進階

| 課 | 主題 | 對應 MiniMind | 預估時間 |
|---|---|---|---|
| [12](04-advanced/12-lora) | LoRA 與參數高效微調 | 秩與低秩分解、初始化與縮放、合併；`model_lora.py` | 5–6 小時 |
| [13](04-advanced/13-distillation) | 知識蒸餾 | 軟標籤、KL 散度、溫度與 T²、前向／反向 KL；`train_distillation.py` | 5–6 小時 |
| [14](04-advanced/14-dpo) | 偏好對齊與 DPO | RLHF、Bradley–Terry、DPO 完整推導；`train_dpo.py` | 7–9 小時 |
| [15](04-advanced/15-rl) | 強化學習：PPO 與 GRPO | 策略梯度、baseline、GAE、PPO 裁剪、k3、GRPO／CISPO、reward hacking；`train_grpo.py`、`train_ppo.py` | 10–12 小時 |

講義中的行號對應本 repo 的程式碼（上游 2026-11-22 版）。上游更新後行號可能會偏移。

## 重新產生 PDF 與 notebook

```bash
bash lecture/tools/build.sh                                       # 全部
bash lecture/tools/build.sh lecture/02-model/08-attention          # 單一課
```

需要 XeLaTeX（含 `xeCJK`）、Noto CJK TC 字型、Pygments；執行 notebook 需要 `torch`、`transformers`、`datasets`。
notebook 由各課的 `notebook_src.py` 產生，請改原始檔，不要直接改 `.ipynb`。lab 執行時產生的暫存檔放在 repo 根目錄的 `_lab_tmp/`。
