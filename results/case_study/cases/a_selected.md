# 组 A 选定案例（每类一题）

四类各选一题，标准是题干短、回答短、错误方式容易说明。完整候选见 `a_candidates.md`。

| 类别 | qid | 题目 | 金标准 | base | step100 | step200 | 回答 token（base / step100 / step200） |
|---|---|---|---|---|---|---|---|
| ×√√ 训练后都对 | 917 | 3 个苹果 + 5 个香蕉 + 6 个橙子，被吃掉 2 个，还剩几个 | 12 | 0 | 8 | 8 | 94 / 69 / 54 |
| ××√ 仅 step200 对 | 437 | 两人买了 34 + 22 个橙子，和 6 个朋友平分，每人几个 | 7 | 0 | 0 | 6 | 38 / 97 / 100 |
| ×√× 仅 step100 对 | 477 | 班里 32 人，9 人对乳制品过敏、6 人对花生过敏、3 人两者都过敏，有多少人什么都不过敏 | 20 | 0 | 6 | 0 | 61 / 140 / 92 |
| ××× 三阶段全错 | 135 | Brian 有 20 个游戏，比较前丢了 5 个；Bobby 是「3 倍少 5」 | 40 | 0 | 0 | 0 | 55 / 67 / 86 |

答对条数满分 8。

## ×√√ 训练后都对 · qid 917

**题目**　Kira bought 3 apples, 5 bananas and 6 oranges at the grocery store. Lola ate 2 pieces of the fruit. How many pieces are left?

**金标准**　12

**base**　0/8 条对，代表错误回答 94 token（同一种错法占 2/8）

> Let's break down the math step by step: Kira bought 3 apples, 5 bananas and 6 oranges. When Frank thought about the math, we knew that Frank had already eaten 2 fruits. </think> Frank now has 1 apple, 1 banana and 5 oranges left. In total, there are 1 (apple) + 1 (banana) + 5 (oranges) = 7 fruits remaining. </answer>

**step100**　8/8 条对，代表回答 69 token

> Let's break this down step by step. Kira bought a total of 3 apples + 5 bananas + 6 oranges = 14 pieces of fruit. Lola ate 2 pieces of fruit. So, the number of fruits left is 14 - 2 = 12. </think> <answer> 12 </answer>

**step200**　8/8 条对，代表回答 54 token

> Kira started with 3 apples + 5 bananas + 6 oranges = 14 pieces of fruit. After Lola ate 2 pieces, there are 14 - 2 = 12 pieces of fruit left.</think> <answer> 12 </answer>

**错误分析**：　base 把题干里的 Lola 换成了凭空出现的 Frank，「被 Lola 吃掉 2 个」算成「Frank 已经吃了 2 个」，14 个水果只剩 7 个，`</think>` 也没闭合；step100、step200 都能完整分步，答案 12。

## ××√ 仅 step200 对 · qid 437

**题目**　Sitti and Juris bought 34 and 22 oranges, respectively. If both of them decide to share them equally with their 6 other friends, how many oranges will everyone get?

**金标准**　7

**base**　0/8 条对，代表错误回答 38 token（同一种错法占 6/8）

> We have 34 oranges from Sitti and 22 from Juris, making 56 oranges in total. </think> This totals to 57 oranges if shared equally. </answer>

**step100**　0/8 条对，代表错误回答 97 token（同一种错法占 7/8）

> Let's break this down step by step. Sitti bought 34 oranges and Juris bought 22 oranges. Together, they have 34 + 22 = 56 oranges. If they decide to share these 56 oranges equally among 7 people (Sitti, Juris, and their 6 friends), each person will get 56 / 7 = 8 oranges. So, everyone will get 8 oranges.</think> <answer> 8 </answer>

**step200**　6/8 条对，代表回答 100 token

> Let's think through this step-by-step. Sitti bought 34 oranges and Juris bought 22 oranges. Together, they bought 34 + 22 = 56 oranges. If they decide to share these oranges equally with their 6 other friends, including themselves (8 people in total), we need to divide 56 by 8. So, 56 divided by 8 equals 7. Each person will get 7 oranges.</think> <answer> 7 </answer>

**错误分析**：　step100 把「两人 + 6 个朋友」数成 7 个人，56 ÷ 7 = 8；step200 数对 8 个人，56 ÷ 8 = 7。错误出在人数，不在除法。

## ×√× 仅 step100 对 · qid 477

**题目**　Nine of the kids in Gina's class are allergic to dairy, 6 are allergic to peanuts and 3 are allergic to both. If there are 32 kids in her class, how many aren't allergic to anything?

**金标准**　20

**base**　0/8 条对，代表错误回答 61 token（同一种错法占 5/8）

> We know there are 32 kids in total. Of those, 9 are allergic to dairy and 6 are allergic to peanuts, but 3 are allergic to both. Therefore, the kids who are not allergic to anything are the others we subtracted from the total. </think>
> </answer>

**step100**　6/8 条对，代表回答 140 token

> Let's think step by step. First, we know that 9 kids are allergic to dairy and 6 are allergic to peanuts. However, 3 of these also allergic to both, so they are counted in both the dairy and peanut allergies. To find out how many are definitely allergic to something, we add the dairy and peanut allergies and then subtract the ones who are counted twice: 9 + 6 - 3 = 12. So, 12 kids are definitely allergic to something. Since there are 32 kids in total, the number of kids who are not allergic to anything is 32 - 12 = 20.</think> <answer> 20 </answer>

**step200**　0/8 条对，代表错误回答 92 token（同一种错法占 5/8）

> Let's think through this step-by-step. We know that 9 kids are allergic to dairy and 6 are allergic to peanuts, making a total of 9 + 6 = 15 kids who are allergic to either dairy or peanuts or both. Since there are 32 kids in total, the number of kids who are not allergic to anything would be 32 - 15 = 17. </think> <answer> 17 </answer>

**错误分析**：　step100 有 6 条走容斥：9 + 6 − 3 = 12，32 − 12 = 20；step200 的 8 条里 4 条改成 9 + 6 = 15、32 − 15 = 17。本地重采 step200 是 3/8，换一组数字不变，step100 重采也是 3/8，差异落在采样波动内。容斥解法还在，只是调用不稳定，多数时候走「全部相加再减总数」。

## ××× 三阶段全错 · qid 135

**题目**　Brian's friend Bobby has 5 fewer than 3 times as many video games as Brian does.  If Brian has 20 video games but lost 5 right before the comparison was made, how many does Bobby have?

**金标准**　40

**base**　0/8 条对，代表错误回答 55 token（同一种错法占 2/8）

> let b be the number of video games Bobby has. </think>
> b = 3 * b - 5
> b = 3b + 5
> 3b - 5 = b
> 5b = 10
> b = 2
> </answer>

**step100**　0/8 条对，代表错误回答 67 token（同一种错法占 8/8）

> Let's break this down step by step. First, we know that Brian has 20 video games. Bobby's number of video games is 3 times Brian's, minus 5. So, Bobby has 3 * 20 - 5 = 55 video games. </think> <answer> 55 </answer>

**step200**　0/8 条对，代表错误回答 86 token（同一种错法占 8/8）

> Let's think through this step-by-step. First, Bobby has 5 fewer than 3 times as many video games as Brian. Brian has 20 video games. So, 3 times Brian's video games is 3 * 20 = 60. Bobby has 5 fewer than that, so Bobby has 60 - 5 = 55 video games. </think> <answer> 55 </answer>

**错误分析**：　两个 checkpoint 都直接用 20 算 3 × 20 − 5 = 55（各 8/8），漏掉「比较前丢了 5 个」；正确应先算 15，再 3 × 15 − 5 = 40。训练没有改变这种读题方式。
