import torch
from student_ops import masked_token_mean

values = torch.tensor([
    [2.0, 4.0, 100.0],
    [6.0, 100.0, 100.0],
], requires_grad=True)

mask = torch.tensor([
    [True, True,  False],
    [True, False, False],
])

loss = masked_token_mean(values, mask)

# 计算 loss 对 values 中每个元素的导数
loss.backward()

print("loss =", loss.item())
print("values.grad =")
print(values.grad)