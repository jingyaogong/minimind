# MiniMind Datasets

将所有下载的数据集文件放置到当前目录.

Place the downloaded dataset file in the current directory.

### 检查 Agent RL 的校验目标 / Check Agent RL targets

在仓库根目录运行以下命令。它按训练器实际保留的历史消息和工具清单分组，检查同一输入是否出现多组 `gt`。JSON 报告给出每组目标的记录数和首个源文件行号。空目标属于开放式样本，会跳过。目标顺序不影响比较，重复项会保留。

Run from the repository root to find repeated inputs assigned different targets. The check compares stored messages before the final assistant turn, including tool schemas and their order. The JSON report gives counts and one-based source lines for each target combination. Open-ended rows with empty targets are skipped.

```shell
python dataset/check_agent_targets.py dataset/agent_rl.jsonl --examples 3
```

退出码 0 表示目标一致，1 表示存在不同标注，2 表示文件或格式错误。不同写法可能表达同一个答案，需结合题目与工具判断。例如，未指定时区的时间题应核对工具声明的默认时区。

Exit codes are 0 for consistent targets, 1 for differing annotations, and 2 for invalid input. Review the cited rows since different spellings may express the same answer. For a clock question with no timezone, check the default in the tool schema.
