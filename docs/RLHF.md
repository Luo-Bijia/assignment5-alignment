# OpenAI的原始RLHF概念

> “Reinforcement Learning” part of RLHF comes from the fact that we do not get a per-token loss, as we have in SFT, since in that setting we are given a reference response. Instead, we train the model to optimize for a scalar reward signal that measures how appropriate a complete response is for a given prompt. The “HF” indicates that, at least in the original method, this reward signal was obtained from fitting a model on data from human annotators, who manually ranked the given sets of responses.

➡️ **“没有唯一标准答案、但人能判断哪个回答更好时，怎样利用这种判断来训练模型？”**

它既是在介绍经典 RLHF，也是在解释：**为什么后面要引出更简单的 DPO。**

## 1. 从 SFT 的“照着答案学”，转向“根据评价学”

SFT，数据是：

> prompt → 参考 response

参考回答的每个 token 都可以充当 label，模型逐位置学习“这里应该接哪个 token”。

但很多任务没有唯一正确表达。例如：

> 用通俗语言解释什么是递归。

两份回答可能都正确，但一份清楚易懂，另一份晦涩啰嗦。我们希望模型学会前者的风格，却不一定要求它逐字复现某个参考答案。

所以监督信息可以改成：

> **对于这个问题，回答 A 比回答 B 更好。**

注意，原文的“没有 per-token loss”容易误解：**不是 RL 无法构造 token 级的可微 loss，而是没有像 SFT 那样现成的逐 token 标准答案。** 你前面实现的 advantage × token log-prob，就是把整段回答的评价转成训练梯度的一种方式。

## 2. 人类先提供“偏好”，不是持续给每次生成打分

经典流程先让模型针对同一个 prompt 生成 \(K\) 个回答，再请人排序。

排序之后，可以得到这样的训练样本：

\[ (x,\;y_w,\;y_l) \]

其中：

- \(x\)：问题。
- \(y_w\)：人类更喜欢的回答，winner。
- \(y_l\)：人类不太喜欢的回答，loser。

人类排序很贵，不能在后续大量训练中，每生成一个回答就重新找人评价。

**因此需要训练一个自动裁判，去学习人的判断。** 这就是 reward model，奖励模型。OpenAI 的 InstructGPT 就采用了“示范数据做 SFT，再通过人类排序进行偏好对齐”的路线。[InstructGPT 论文](https://arxiv.org/abs/2203.02155)

## 3. 那个公式，其实是在训练“裁判”

为了避免和生成模型的参数混淆，我们把奖励模型参数写成 \(\phi\)：

\[ \mathcal L_{\mathrm{RM}} = -\log \sigma\left( r_\phi(x,y_w)-r_\phi(x,y_l) \right) \]

这里输入的是**两份现成的回答**，奖励模型分别给它们打分。

这个 loss 只想推动一件事：

\[ \boxed{r_\phi(x,y_w)>r_\phi(x,y_l)} \]

直观理解：

- 人更喜欢 A，模型也给 A 更高分 → 判断一致，loss 较小。
- 人更喜欢 A，模型却给 B 更高分 → 判断相反，loss 较大。

**人不需要告诉它“A 应该得 8.5 分”，只需告诉它“A 比 B 好”。** 模型通过大量这种比较，学出自己的评分方式。评分是标量，不必限定在 0～1。

原文说“移除最终输出层，再加一个标量输出层”，意思就是：

> 保留语言模型理解文本的能力，但把“输出词表上的概率”改成“输出这份回答的分数”。

这一步训练的是**评价回答的模型**，还不是在优化生成回答的模型。

## 4. 再用这个裁判，训练“答题者”

奖励模型训练好后，经典 RLHF 接着执行：

```
生成模型回答问题
        ↓
奖励模型给整段回答打分
        ↓
用 PPO 更新生成模型
        ↓
让它更容易生成高评分回答
```

此时要分清两个角色：

| 模型                   | 工作                             |
| ---------------------- | -------------------------------- |
| 生成模型／policy       | 生成回答，是这阶段要优化的对象   |
| 奖励模型／reward model | 评价回答，通常在该阶段固定不更新 |

**这与你已经掌握的 GRPO 在大方向上是相通的：生成 → 评分 → 更新。**

区别之一是，你之前 GSM8K 的评分主要来自程序检查答案；这里面对开放式回答，没有简单的标准答案检查器，所以用**从人类偏好中学出来的奖励模型**评分。

## 5. 为什么还要加 KL 和预训练目标？

因为：

> **把奖励模型的评分提高，不一定等于真正让回答变好。**

生成模型可能钻裁判的空子，或为了优化某些偏好而损失原来的能力。

原文提到的两个约束，各自解决不同问题：

- **KL 惩罚**：限制生成模型偏离原来的 SFT 模型太远，避免为了追分而发生过大变化。
- **辅助预训练目标**：继续混入原本的语言建模学习，缓解通用能力退化。

所以这并不是简单的“给分越高越好”，而是：

> **提高偏好得分，同时控制模型变化，并尽量保留原有能力。**

## 6. 最后为什么突然引出 DPO？

因为上面的流程环节很多：收集排序、训练奖励模型、生成新回答、运行 PPO、控制偏离……

DPO 则提出：**能否直接使用偏好对来训练生成模型，省去单独训练奖励模型和在线 PPO 的过程？**

它利用 \((x,y_w,y_l)\) 和固定参考模型，通过一个直接的偏好损失更新语言模型。原始 DPO 不需要在训练过程中不断采样新回答。[DPO 论文](https://arxiv.org/abs/2305.18290)

因此，可以把整段浓缩成：

> **SFT：人告诉模型“该怎么回答”。
> 经典 RLHF：人教会裁判“什么回答更好”，再让模型向裁判争取高分。
> DPO：直接利用人的比较结果训练模型，省去中间那套显式裁判＋PPO 流程。**

所以它不只是历史背景——**这里引入的偏好对、奖励差和参考模型，正是理解后面 DPO 的铺垫。**

-----

# ✨ DPO的训练信号显化

DPO的训练损失本质上是**给“一对回答”计算一个训练损失：当前模型是否比原来的参考模型，更偏向人类选择的回答。**



它**不需要生成新回答，也不需要奖励模型打分**。问题、chosen 和 rejected 都已经在你的 HH 数据里了。

## 1. 首先，模型能给一份现成回答计算什么？

你前面实现过 `get_response_log_probs`：给定文本，计算模型对每个实际 token 的 log-prob。

把回答中各 token 的 log-prob **相加**，就得到整份回答的条件 log-prob：

\[ \log \pi_\theta(y\mid x) = \sum_{t=1}^{L} \log\pi_\theta(y_t\mid x,y_{<t}) \]

直观上，它表示：

> **看到问题 \(x\) 后，这个模型有多大倾向生成这一整份回答 \(y\)。**

它不是“回答正确率”。例如，模型可能很容易生成一个常见但错误的说法。

注意：这里是 **token log-prob 求和，不是平均**。

## 2. DPO 对一条数据，要比较四个这样的数

一条数据包含：

- \(x\)：instruction。
- \(y_w\)：chosen response。
- \(y_l\)：rejected response。

另外有两个模型：

- \(\pi_\theta\)：正在训练的模型。
- \(\pi_{\mathrm{ref}}\)：固定的参考模型，通常是 DPO 开始前的 SFT 模型副本。

例如，四个分数可能是：

| 模型     | chosen 的 log-prob | rejected 的 log-prob | 两者之差 |
| -------- | ------------------ | -------------------- | -------- |
| 当前模型 | −100               | −104                 | **4**    |
| 参考模型 | −103               | −104                 | **1**    |

因为 −100 大于 −104，所以当前模型对 chosen 的概率更高。

但 DPO 不只问“当前模型更喜欢 chosen 吗”，还要问：

> **与参考模型相比，这种偏好增强了多少？**

上面的例子就是：

\[ m=4-1=3 \]

注：**跟原公式的计算顺序相比利用了一下 \[ (a-b)-(c-d)=(a-c)-(b-d) \]。**

这个 \(m\) 就是两种模型的“偏好差距之差”。 — ==也就是将（preference相较于rejected的）$\Delta$（reward）的增益值作为训练信号==。

## 3. 再把这个差距变成一个 loss

单条数据的 DPO loss 是：

\[ \mathcal L = -\log\sigma\left( \beta \left[ \underbrace{\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)}_{\text{当前模型的偏好差距}} - \underbrace{\log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x)}_{\text{参考模型的偏好差距}} \right] \right) \]

这是原始 DPO 的偏好目标，这里的 \(\sigma\) 是 **sigmoid 函数**，目的是将经过 \(\beta\) 缩放的“偏好差距之差”转换成**模型隐含的“chosen 比 rejected 更受偏好”的概率**。[DPO 论文，第 4 节](https://arxiv.org/html/2305.18290v3#S4)

继续用上面的数字，假设 \(\beta=0.1\)：

\[ \mathcal L=-\log\sigma(0.1\times3)\approx0.554 \]

只需抓住：

- 当前模型相对于参考模型，**更偏向 chosen** → \(m\) 更大 → loss 更小。
- 当前模型反而更偏向 rejected → \(m\) 更小 → loss 更大。

**函数最终返回的，就是这一对回答对应的一个标量 loss。** 后续训练再对 batch 中各条数据的 loss 聚合、反向传播；参考模型不更新。

一个有用的直观检查是：训练刚开始，当前模型与参考模型相同，那么 \(m=0\)，loss 就是：

\[ -\log\sigma(0)=\log2\approx0.693 \]

这不意味着模型此时对两份回答的概率相同，而是**它与参考模型的偏好差距相同**。

## 4. 那段“prompt probability cancels”在说什么？

说明一个**计算上的等价关系**。

对于同一个模型：

\[ \log\pi(x,y)=\log\pi(x)+\log\pi(y\mid x) \]

所以：

\[ \begin{aligned} \log\pi(x,y_w)-\log\pi(x,y_l) &= [\log\pi(x)+\log\pi(y_w\mid x)]\\ &\quad-[\log\pi(x)+\log\pi(y_l\mid x)]\\ &= \log\pi(y_w\mid x)-\log\pi(y_l\mid x) \end{aligned} \]

**两份回答共用同一个问题，因此问题部分的分数在相减时抵消了。**

例如，同一模型给问题部分的 log-prob 是 −50：

| 计算范围   | chosen | rejected | 相减 |
| ---------- | ------ | -------- | ---- |
| 只算回答   | −100   | −104     | 4    |
| 问题＋回答 | −150   | −154     | 4    |

因此，**虽然 DPO 真正比较的是回答概率，你也可以计算两条完整文本的 log-prob，再相减，得到同样的差距。**

前提是：同一个模型下，两条文本的 **prompt token 前缀完全相同**。当前模型和参考模型各自在内部完成抵消，不要求它们给 prompt 相同的分数。

## 5. Alpaca template 和 EOS 是干什么的？

Alpaca 模板决定模型实际看到的文本：

> 固定说明＋Instruction＋Response

你分别填入 chosen 和 rejected，就得到两条待评分文本。两条文本在回答开始前应该完全一致。

末尾加 EOS，则让回答的分数也包括：

> **“生成完这份回答后，在这里结束”的概率。**

所以整题可以浓缩成一句话：

**用两个模型给两份现成回答计算四个序列 log-prob，比较“偏好差距相对参考模型的变化”，再把它转换成单条 DPO loss。**
