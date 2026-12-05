# 阶段 7：强化学习对齐（保姆级笔记，进阶可选）

> 公共模块：`trainer/rollout_engine.py`、`trainer/trainer_utils.py`（先读这两个）
> 算法脚本：`train_dpo.py`、`train_ppo.py`、`train_grpo.py`、`train_agent.py`
> 目标：理解「用奖励信号替代标准答案」的范式；能画出 DPO/PPO/GRPO 的优化目标差异，说出「为什么 GRPO 能省掉 critic」。
> 前置：阶段 3 的 loss、阶段 4 的 `generate`、阶段 5 的对话格式。没有这些基础看 RL 会非常吃力。

---

## 0. 先建立「整体画面」

SFT 的问题是：它学的「标准答案」是**单一固定的**，而人类偏好是**多维、模糊、相对**的——「哪个回答更好」往往没有唯一标准答案，只有「A 比 B 好」的相对判断。

强化学习对齐的思路：**不再给模型标准答案，而是给一个「奖励信号」（reward），让模型通过采样-打分-更新，自己学会产出高分回答。**

```
① 采样 rollout：模型生成 N 个回答
② 打分 reward：奖励模型/规则给每个回答打一个分数
③ 更新 policy：根据分数和「新旧策略的差异」更新模型
④ 回到 ①，反复迭代
```

和 SFT 的本质区别一句到位：**SFT 用「对错」教模型，RL 用「好坏」教模型。**

---

## 1. 先读公共模块：rollout_engine.py + trainer_utils.py

### 1.1 compute_per_token_logps：RL 的「原材料」

RL 需要知道模型**对每个已生成 token 的（对数）概率**——这是所有 RL 算法都要吃的基础数据：

```python
def compute_per_token_logps(model, input_ids, n_keep, attention_mask=None):
    # input_ids: [B, L]，包含 prompt + 已生成的回答
    # B：batch 大小；L：完整输入长度；V：词表大小
    # n_keep：要计算概率的末尾回答 token 数，要求 n_keep >= 1
    # attention_mask：输入的有效位置掩码
    #
    # 注意：这里的 unwrapped、... 是原示意代码中的占位写法，
    # 实际运行时需要明确模型对象，并补上 attention_mask 等参数。

    # 只保留最后 n_keep + 1 个位置的 logits：
    # 多取一个位置，是因为“前一个位置的输出预测后一个 token”。
    #
    # 例如：
    # input_ids = [P1, P2, P3, A1, A2, A3]，n_keep = 3
    # 保留位置：             P3  A1  A2  A3
    # 它们分别预测：         A1  A2  A3  下一个未知 token
    #
    # [:, :-1, :] 去掉最后那个预测未知 token 的位置，
    # 使剩余 logits 与回答 [A1, A2, A3] 一一对应。
    # 最终 logits.shape = [B, n_keep, V]
    logits = unwrapped(
        input_ids, ..., logits_to_keep=n_keep + 1
    ).logits[:, :-1, :]

    # 保存 batch 中每条样本的回答 token 对数概率
    per_token_logps = []

    # 沿 batch 维度逐条处理样本，而不是逐 token 循环：
    # logits_row.shape = [n_keep, V]
    # ids_row.shape    = [n_keep]，即该样本实际生成的回答 token ID
    for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
        per_token_logps.append(
            torch.gather(
                # 对词表维度做 log_softmax：
                # 得到每个位置上，所有候选 token 的对数概率
                # shape: [n_keep, V]
                logits_row.log_softmax(dim=-1),

                # 沿词表维度取值
                1,

                # 每行用实际生成的 token ID 作为索引
                # [n_keep] -> [n_keep, 1]
                ids_row.unsqueeze(1),
            )
            # gather 输出 [n_keep, 1]，去掉最后一个大小为 1 的维度
            # 得到 [n_keep]：每个实际回答 token 的对数概率
            .squeeze(1)
        )

    # 将 B 条样本的结果堆叠起来
    # 返回 shape: [B, n_keep]
    # result[b, t] = log P(该回答 token | prompt + 它之前的回答 token)
    return torch.stack(per_token_logps)
```

逻辑：把每个位置预测出的 `logits` 做 `log_softmax`，再用 `gather` 取出**该位置实际生成的那个 token** 对应的对数概率。结果是一个「每个 token 的对数概率」序列，是后续算 ratio、KL 的原料。

### 1.2 RolloutEngine：采样引擎的抽象

```python
class RolloutEngine(ABC):
    def rollout(self, prompt_ids, ..., num_generations, max_new_tokens, temperature) -> RolloutResult: ...
    def update_policy(self, model): ...
```

两个实现：
- **TorchRolloutEngine**（本地）：直接调 `model.generate`（阶段 4 学过），返回 `output_ids / completion_ids / per_token_logps / completions`。
- **SGLangRolloutEngine**（加速）：把请求 `POST` 到 `sglang` 推理服务器，用独立的高吞吐引擎做 rollout，训练进程和推理服务解耦——大模型 RL 里 rollout 是吞吐瓶颈，所以单独起服务加速。

关键中间产物 `RolloutResult`：

```python
@dataclass
class RolloutResult:
    output_ids       # 完整序列 [prompt + completion]
    completion_ids   # 只含生成的回答部分
    per_token_logps  # 每个生成 token 的对数概率
    completions      # 解码后的文本（给 reward model 打分用）
    prompt_lens      # 每条 prompt 的长度
    completion_mask  # 哪些位置是有效生成（补 padding 的 mask）
```

### 1.3 trainer_utils 里的 reward 相关

- `LMForRewardModel`：封装一个奖励模型，`get_score(messages, response)` 给回答打一个 -3~3 的分数。
- `safe_math_eval`：安全求值数学表达式（替换危险的 `eval`），agent 里用来执行 `calculate_math` 工具。

---

## 2. DPO：直接优化偏好对（最简单）

### 2.1 核心思想

DPO 不需要 reward model、不需要采样迭代，**直接用「chosen（好回答）vs rejected（坏回答）」的偏好数据对**训练。数学上它把「先学奖励模型再优化」的两步 RLHF 合并成一步，直接优化策略。

### 2.2 loss 公式（train_dpo.py）

```python
def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)
    # chosen/rejected 各占 batch 一半
    pi_logratios  = chosen_policy - reject_policy      # 策略：好答案相对坏答案的概率比
    ref_logratios = chosen_ref    - reject_ref         # 参考：同上的基线
    logits = pi_logratios - ref_logratios              # 相对提升
    loss = -F.logsigmoid(beta * logits)                # 让「好答案相对坏答案」的概率尽量大
    return loss.mean()
```

解读：
- `policy_log_probs` 是**当前模型**（要优化的），`ref_log_probs` 是**冻结的参考模型**（SFT 时的快照）。
- `beta`（默认 0.15）控制「偏离参考模型」的力度，防止模型为了讨好偏好而乱跑。
- 目标：让「chosen 相对 rejected 的概率优势」持续变大，同时别离参考模型太远。

### 2.3 数据怎么构造（DPODataset）

阶段 3 的 `lm_dataset.py` 里 `DPODataset`：读 `{chosen, rejected}` 对，各自 `apply_chat_template` 展开，`generate_loss_mask` 只标记 answer 区，构造出 `x_chosen/y_chosen/mask_chosen` 和 `x_rejected/...`。

**一句话**：DPO 是「比较式学习」——不告诉你满分答案，只告诉你「这个比那个好」。

---

## 3. PPO：经典 RLHF（最重，含 critic/reward model）

### 3.1 核心思想

PPO 是经典强化学习算法，需要四样东西：
- **policy（演员 actor）**：要被优化的模型本身；
- **critic（评论家）**：一个额外的 `value_head`，估计「当前状态的价值」，用来算优势；
- **reward model**：给完整回答打分；
- **ref model**：冻结的参考模型，算 KL 防止跑偏。

### 3.2 CriticModel：多一个 value head

```python
class CriticModel(MiniMindForCausalLM):
    def __init__(self, params):
        super().__init__(params)
        self.value_head = nn.Linear(params.hidden_size, 1)   # 输出单个价值标量
    def forward(self, input_ids, attention_mask, **kwargs):
        hidden_states = self.model(...)[0]
        hidden_states = self.model.norm(hidden_states)
        values = self.value_head(hidden_states).squeeze(-1)  # 每个位置一个价值
        return values
```

critic 就是「同款模型 + 一个价值头」，它**不是**给回答打分的 reward model，而是预测**每个 token 位置的「未来累计奖励」**（value function）。

### 3.3 优势函数 Advantage 的估计（GAE）

PPO 的核心是算「advantage（优势）」——这个动作比期望好多少：

```python
for t in reversed(range(gen_len)):                        # 从后往前
    nv = old_resp_values[:, t+1] if t < gen_len-1 else 0.0
    delta = token_rewards[:, t] + gamma * nv - old_resp_values[:, t]  # TD 误差
    lastgaelam = delta + gamma * lam * lastgaelam         # GAE 累加
    advantages = ...                                      # 标准化
    returns = advantages + old_resp_values                # 目标价值
```

- `gamma`：折扣因子（重视短期奖励 vs 长期）；
- `lam`：GAE 的平滑系数；
- `token_rewards`：只有序列**最后一个 token** 挂上完整回答的 reward，其余位置是 0（奖励是稀疏的，只在回答结束时给）。
- GAE 把这些稀疏奖励沿时间反向传播，算出每个 token 的「优势」。

### 3.4 两个 loss：policy loss（裁剪）+ value loss

```python
ratio = torch.exp(log_ratio)                              # 新策略 / 旧策略 的概率比
policy_loss = max(-adv * ratio, -adv * clip(ratio, 1-ε, 1+ε))   # PPO 核心：裁剪
value_loss  = 0.5 * (clip(value - old_value) - returns)^2      # critic 的价值回归
```

**PPO 的灵魂是「裁剪（clip）」**：`ratio` 是「新策略相对旧策略变心了多少」。如果变心太大（`ratio` 超出 `[1-ε, 1+ε]`），就**裁断**，防止一次更新把策略改得面目全非（`ε=clip_epsilon`，通常 0.2）。

critic 的 `value_loss` 用 `returns`（优势+旧价值）作为回归目标，训练 critic 更准确地估计价值。

---

## 4. GRPO：省掉 critic（DeepSeek-R1 的思路）

### 4.1 核心思想

PPO 要训一个 critic（评论家网络），既占显存又难训。GRPO（Group Relative Policy Optimization）的洞察是：**critic 的作用是提供「基线」来算优势，但基线其实可以用「同一组内的相对奖励」来代替。**

做法：对每个 prompt，**采样一组 G 个回答**（`num_generations`），用**组内的相对排名**算优势，不需要 critic 估计价值。

### 4.2 loss 公式（train_grpo.py）

```python
grouped_rewards = rewards.view(-1, args.num_generations)          # [B, G]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(G)         # 组内均值
std_r  = grouped_rewards.std(dim=1).repeat_interleave(G)          # 组内标准差
advantages = (rewards - mean_r) / (std_r + 1e-4)                  # 组内相对优势！

# GRPO 版（和 PPO 一样用 ratio 裁剪，但没有 critic）
ratio = torch.exp(per_token_logps - old_per_token_logps)
clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
per_token_loss1 = ratio       * A
per_token_loss2 = clipped_ratio * A
per_token_loss = -(min(per_token_loss1, per_token_loss2) - beta * per_token_kl)
policy_loss = (per_token_loss * mask).sum() / mask.sum()
```

三个关键：
- **优势来自「组内标准化」**而不是 critic：`(reward - 组内均值) / 组内标准差`。
- **保留 PPO 的 ratio 裁剪**（防策略突变）。
- **KL 惩罚用近似公式**（`exp(x)-x-1`，GRPO 原论文的近似 KL）替代 PPO 里跑一个完整 ref_model。

### 4.3 为什么 GRPO 能省掉 critic？

一句话：**PPO 用 critic 算优势基线；GRPO 用「同 prompt 的一组回答的相对好坏」当基线。** 既然「这个回答比同组其他回答好多少」已经天然包含了「期望水平」的信息，就不需要再训练一个 critic 去估计绝对价值。省掉 critic = 省一半显存 + 少调一个网络的超参，这就是 DeepSeek-R1 选 GRPO 的原因。

---

## 5. 三个算法对比 + 扩展（train_agent.py）

| 维度 | DPO | PPO | GRPO |
|---|---|---|---|
| 需要 reward model？ | ✗（用偏好对） | ✓ | ✓ |
| 需要 critic？ | ✗ | ✓ | ✗ |
| 需要采样 rollout？ | ✗（离线数据） | ✓（在线） | ✓（在线，一组 G 个） |
| 优势怎么算？ | 无（直接比好/坏） | GAE（critic 估计） | 组内标准化 |
| 成本 | 最低 | 最高 | 中 |
| 推荐 | 数据易得时首选 | 经典但重 | 现代主流（R1） |

### 5.1 train_agent.py：Agentic RL（工具调用 + 自适应思考）

这是 GRPO 的「多轮工具调用」扩展版。核心差异在 rollout（`rollout_single`）：

- 模型回答若包含 `<tool_call>`，就**真实调用工具**（`calculate_math`/`get_current_weather`/`translate_text` 等 mock 工具），把结果作为 `tool` 消息拼回对话，**再继续生成**（最多 `max_turns` 轮）。
- reward 除了奖励模型分数，还检查 `gt`（ground truth）是否出现在回答里、是否成功调用了工具、是否在思考。
- 这样训练出的模型学会了「**需要查天气/算数时，先调用工具再回答**」，而非硬猜。

GRPO 的优势计算被复用（`grouped_rewards`、`advantages` 那段和 train_grpo.py 一模一样），只是 rollout 变多轮 + reward 变多维。

---

## 6. 检验标准与面试自测

**检验标准**：能画出 DPO、PPO、GRPO 各自的优化目标差异，并说出「为什么 GRPO 能省掉 critic」。

**自测题**：

1. RLHF 相比 SFT 的本质区别？ → SFT 学「对错（标准答案）」，RL 学「好坏（奖励信号）」。
2. DPO 为什么不需要 reward model？ → 直接从偏好对 (chosen, rejected) 优化，绕过显式奖励建模。
3. PPO 里的 critic 是什么？advantage 怎么来的？ → 一个带 value_head 的网络估计每个状态的价值；advantage 通过 GAE 从稀疏奖励反向算出。
4. PPO 的 clip 是干什么的？ → 限制新旧策略比，防止一步更新过大导致策略崩溃。
5. GRPO 为什么能省掉 critic？ → 用「同一 prompt 一组回答的相对好坏（组内标准化）」代替 critic 估计的优势基线。
6. 为什么说 rollout 是 RL 的吞吐瓶颈？SGLang 引擎解决什么？ → 每次更新都要先采样大量回答，推理吃算力；SGLang 用独立高吞吐服务专门做 rollout，与训练解耦。

---

> 阶段 7 通关，全链路完结。至此你已经走过完整路径：跑通推理 → 精读结构 → Tokenizer → 预训练 → 解码 → SFT → LoRA/蒸馏 → RL 对齐。整个 MiniMind 项目的训练范式全部贯通。