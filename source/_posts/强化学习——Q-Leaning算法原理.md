---

title: 强化学习——Q-Leaning算法原理        # 标题
tags: 强化学习             # 标签
categories:               # 分类
description: 通过估计每个状态动作对的价值函数Q值来指导智能体在每个状态下选择最佳的动作  # 描述
top_img:  # 顶部背景图
cover: /img/20180619195404915.png   # 文章封面

---

## 一、什么是Q-learning？

Q-learning是一种经典的强化学习算法，用于解决马**尔可夫决策过程**（Markov Decision Process，MDP）中的控制问题。它是基于**值迭代**（Value Iteration）的思想，<u>通过估计每个状态动作对的价值函数Q值来指导智能体在每个状态下选择最佳的动作。</u>

其算法的基本思想跟主要优势如下：

<u>`Q-Learning`是强化学习算法中**value-based**的算法，Q即为Q（s，a），就是在某一个时刻的`state`状态下，采取动作a能够获得收益的期望，环境会根据`agent`的动作反馈相应的`reward`奖赏，所以算法的主要思想就是将`state`和`action`构建成一张`Q_table`表来存储Q值，然后根据Q值来选取能够获得最大收益的动作。</u>

Q-learning的主要优势就是使用了**时间差分法（融合了蒙特卡洛和动态规划）能够进行off-policy**的学习，使用**贝尔曼方程**可以对**马尔科夫过程**求解最优策略.

## 二、Q-learning的具体例子

### 1、做作业

（这里引用https://zhuanlan.zhihu.com/p/74225549这篇文章的图片）

我们做事情都会有自己的一个行为准则，比如小时候爸妈常说“不写完作业就不准看电视”。所以我们在写作业的状态（state）下，好的行为就是继续写作业，直到写完它，我们还可以得到奖励（reward），不好的行为就是没写完作业就跑去看电视了，被爸妈发现就会被惩罚，这种事情做的多了，也变成了我们不可磨灭的记忆，这其实就是一个Q-learning的决策过程。

![img](https://pic1.zhimg.com/80/v2-4dfaccea88b81ed924ba6639548e1ffc_720w.webp)

首先这张图片我们可以看到**s1,a2,s2**代表写作业，a1代表看电视，**Q**表中的值代表着在某一状态下做某一件事能够得到的奖赏reward,我们可以随意设置**Q**表中的数值，但是我们会发现**Q(s1,a1)=-2**要小于**Q（s1，a2）=1**，所以我们判断要选择**a2**写作业作为我们的下一个行为。现在我们的状态更新成s2，我们还是有两个同样的选择，重复上面的过程，在行为准则**Q-table**中寻找**Q(s2,a1)Q(s2,s2)的值，并比较他们的大小，选取较大的一个。接着根据a2**我们到达**s3**并重复上述的决策过程，**Q-learning**的方法就是这样抉择的。那我们的**Q-table**这张行为决策表又是如何决策的呢？我们来看看。

![img](https://pic2.zhimg.com/80/v2-c2e559f483becc9f52d942b84e1650c1_720w.webp)

回到之前，根据Q表的估计，因为在**s1**中，**a2**的值比较大，通过之前的决策方法我们在**s1**选择了**a2**，并到达**s2**，这时我们开始更新用于决策的**Q表**，接着我们并没有在实际中采取任何行为，而是在**想象**自己在**s2**上采取了**a1,a2**两个行为，分别看看两种行为哪一个的**Q**值大，比如说**Q(s2,a2)的值比Q(s2,a1)的大，所以我们把大的Q（s2,a2）乘上一个衰减值gamma**(eg 0.9)并加上到达**s2**时所获得的奖励**Reward**（这里没有获取到我们的棒棒糖，所以奖励为0），因为会获取实实在在的奖励**Reward**，所以我们将这个作为我们现实中**Q（s1,a2）的值，但是我们之前是根据Q表**估计**Q(s1,a2)的值。所以有了现实值和估计值，我们就可以更新Q(s1,a2)的值，变成新的值。但时刻记住，我们虽然用maxQ(s2)估算了一下s2**的状态，但还没有在**S2**做出任何行为，**s2**的行为决策要等到更新完了以后再重新另外做，这就是**off-policy**的**Q-learning**是如何决策和学习优化决策过程。

![img](https://pic1.zhimg.com/80/v2-0eb9d0a765cadb28016fc0e03431f400_720w.webp)

#### 参数介绍：

- `Epsilon greedy`：是用在决策上的一个策略，<u>以概率ε选择随机动作，以概率1-ε选择当前最优动作</u>，比如epsilon = 0.9的时候，就说明百分之90的情况我会按照Q表的最优值选择行为，百分之10的时间随机选择行为。

  

- `alpha`：学习率，决定这次的误差有多少是要被学习的。

  - 学习率控制着每次更新Q值时所采用的步长。较大的学习率会导致Q值函数的快速更新，可能会使算法更快地收敛，但也可能导致不稳定性和震荡。

  - 如果学习率过大，会导致Q值函数不稳定，可能会导致算法无法收敛或者在局部最优解处震荡。

  - 如果学习率过小，会导致算法收敛速度变慢，可能需要更多的迭代次数才能达到收敛。

    

- `gamma`：对未来reward的衰减值。gamma越接近1，机器对未来的reward越敏感

  - 折现因子控制着未来奖励的折现程度。它决定了智能体对未来奖励的重视程度，<u>越大表示越重视未来奖励。</u>较小的折现因子会导致智能体更多地关注即时奖励，而较大的折现因子会使智能体更多地关注未来奖励。
  - 如果折现因子过小，智能体可能会过于贪婪地选择立即奖励最大的动作，而忽视了长期的累积奖励。
  - 如果折现因子过大，可能会导致智能体过于关注远期奖励，可能会影响算法的收敛速度和稳定性。

这个算法公式也形象的说出了Q表的更新过程，总而言之四句话

- 初始化Q值函数Q(s, a)。
- 不断与环境交互，根据当前策略选择动作，并观察环境的反馈。
- 根据贝尔曼方程更新Q值函数，Q(s, a) ← Q(s, a) + α * [r + γ * max(Q(s', a')) - Q(s, a)]
- 不断迭代直到收敛或达到最大迭代次数。

### 2、走迷宫

(来自对http://mnemstudio.org/path-finding-q-learning-tutorial.htm 的翻译)

![img](https://img-blog.csdn.net/20130717235436015)

![img](https://img-blog.csdn.net/20130717235453953)

![img](https://img-blog.csdn.net/20130717235526812)

![img](https://img-blog.csdn.net/20130717235539125)

![img](https://img-blog.csdn.net/20130717235551546)

![img](https://img-blog.csdn.net/20130717235602062)

![img](https://img-blog.csdn.net/20130717235610093)

![img](https://img-blog.csdn.net/20130717235627750)

#### 代码示意

```python
import numpy as np  
import os
import random

def random_action(V):
    # 找出V中非负元素对应的索引
    index_list = []
    for index, s in enumerate(list(V)):
        if s >= 0:
            index_list.append(index)
    # 从索引列表中随机选择一个索引作为动作
    return random.choice(index_list)

def reward_setting(state_num, action_num):
    # 定义奖励矩阵R
    R = -1 * np.ones((state_num , action_num))
    # 设置特定状态的奖励
    R[0,4] = 0  # 当前状态为0，动作为4时的奖励
    R[1,3] = 0  # 当前状态为1，动作为3时的奖励
    R[1,5] = 100  # 当前状态为1，动作为5时的奖励
    R[2,3] = 0  # 当前状态为2，动作为3时的奖励
    R[3,1] = 0  # 当前状态为3，动作为1时的奖励
    R[3,2] = 0  # 当前状态为3，动作为2时的奖励
    R[3,4] = 0  # 当前状态为3，动作为4时的奖励
    R[4,0] = 0  # 当前状态为4，动作为0时的奖励
    R[4,3] = 0  # 当前状态为4，动作为3时的奖励
    R[4,5] = 100  # 当前状态为4，动作为5时的奖励
    R[5,1] = 0  # 当前状态为5，动作为1时的奖励
    R[5,4] = 0  # 当前状态为5，动作为4时的奖励
    R[5,5] = 100  # 当前状态为5，动作为5时的奖励
    return R 

if __name__ == '__main__':
    action_num = 6  # 动作数量
    state_num = 6  # 状态数量
    gamma = 0.8  # 折现因子
    epoch_number = 200  # 迭代轮数
    condition_stop = 5  # 终止条件

    Q = np.zeros((state_num , action_num))  # 初始化Q值矩阵
    R = reward_setting(state_num , action_num)  # 初始化奖励矩阵

    for epoch in range(epoch_number):
        for s in range(state_num):
            loop = True
            while loop:
                # 获取随机动作a
                a = random_action(R[s,:])
                # 计算最大Q值
                q_max = np.max(Q[a,:]) 
                # 使用Bellman最优迭代方程更新Q值
                Q[s,a] = R[s,a] + gamma * q_max
                s = a
                if s == condition_stop:
                    loop = False
    # 将Q值除以5并转换为整数类型，以便显示
    Q = (Q / 5).astype(int)
    print(Q)

```

![image-20240318213715024](C:\Users\yangtianyu\AppData\Roaming\Typora\typora-user-images\image-20240318213715024.png)

实验结果如上所示，大约训练200轮之后Q 矩阵就可以收敛到理论值，并且理论推导与实验结果一致。

## 三、Q-Learning总结

1. **基于值迭代**：Q-learning是基于值迭代的强化学习算法，通过学习状态动作对的Q值来指导智能体的决策。Q值表示在特定状态下执行特定动作所能获得的累积奖励。
2. **Bellman最优方程**：Q-learning算法利用贝尔曼最优方程更新Q值，该方程表明当前状态动作对的Q值应等于立即奖励加上未来状态的最大Q值的折现值。通过迭代更新Q值，智能体可以逐渐学习到最优的策略。
3. **ε-greedy策略**：在Q-learning中通常采用ε-greedy策略进行动作选择。该策略以概率ε选择随机动作，以概率1-ε选择当前最优动作，以便在探索与利用之间取得平衡。
4. **奖励设置**：Q-learning算法依赖于环境给出的奖励信号来进行学习。智能体通过与环境交互，观察状态转移和奖励信号，并根据奖励信号更新Q值函数。
5. **超参数调优**：Q-learning算法中包括一些重要的超参数，如学习率、折现因子等，需要仔细调优以获得最佳性能。
6. **适用范围**：Q-learning适用于离散动作空间和有限状态空间的问题，特别适用于小规模问题和简单的控制任务。
7. **局限性**：Q-learning算法在面对大规模状态空间和连续动作空间时可能面临挑战，如状态空间爆炸、维度灾难等问题。同时，Q-learning算法对于初始Q值的选择比较敏感，可能需要更多的探索策略来保证收敛性。

## 四、Q-Learning之后的变种算法

1. **Deep Q Network (DQN)**：DQN是一种结合了深度学习和Q-learning的算法，旨在解决Q-learning在高维状态空间和连续动作空间中的应用限制。DQN使用深度神经网络来近似Q值函数，通过经验回放和目标网络等技术来稳定训练过程。
2. **Double Q-learning**：Double Q-learning旨在减少Q-learning中过估计（Overestimation）的问题。在Q-learning中，由于采用最大化操作选择Q值，可能会导致对Q值的过度估计。Double Q-learning通过使用两个独立的Q值函数来解决这个问题，一个用于选择动作，另一个用于评估动作的值。
3. **Dueling Q Network (Dueling DQN)**：Dueling DQN是一种改进的DQN算法，旨在更好地处理状态值函数和动作优势函数之间的关系。它将Q值函数分解为状态值函数和动作优势函数两部分，通过这种方式来提高学习的效率和稳定性。
4. **Prioritized Experience Replay**：Prioritized Experience Replay是一种改进的经验回放方法，用于提高DQN算法的训练效率和样本利用率。它根据TD误差（Temporal Difference Error）对经验进行优先级排序，并以优先级高的经验更频繁地被采样用于训练。
5. **Deep Deterministic Policy Gradient (DDPG)**：DDPG是一种结合了策略梯度方法和DQN的算法，用于解决连续动作空间中的强化学习问题。DDPG使用一个连续动作的确定性策略和一个Q值函数来学习策略，通过深度神经网络来近似这两个函数。
6. **Twin Delayed DDPG (TD3)**：TD3是对DDPG算法的改进，旨在进一步提高算法的稳定性和收敛速度。TD3引入了双Q值网络、延迟更新和噪声调整等技术来减少算法的方差，使其更适用于现实世界的复杂环境中。

