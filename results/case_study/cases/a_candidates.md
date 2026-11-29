# 组 A：r1_zero 三截面候选案例

筛选口径：属于该格（✓ 的模型都答对过、✗ 的模型 0/8），且对的一侧每题至少 5/8 条对；不足 6 道时依次放宽到 3/8、2/8。
排序：对的一侧最差那条降序，其次代表回答总长度升序；全错格按错法集中度排。
⭐ 是建议优先看的题，理由写在小节末尾。

## 011 训练后都对（714 题）

| # | qid | 题面 | 金标准 | base / step100 / step200 | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 917 | Kira bought 3 apples, 5 bananas and 6 oranges at the grocery… | 12 | 0 / 8 / 8 | base 最多未给出可判答案（2/8） | 54 |
| ⭐2 | 105 | Cody eats three times as many cookies as Amir eats. If Amir… | 20 | 0 / 8 / 8 | base 最多未给出可判答案（2/8） | 61 |
| 3 | 842 | While on vacation in Bali, Thea bought a hat from a craftsman… | 10 | 0 / 8 / 8 | base 多数未给出可判答案（4/8） | 62 |
| 4 | 127 | After transferring to a new school, Amy made 20 more friends… | 120 | 0 / 8 / 8 | base 最多算成 Lily has made 50…（1/8） | 62 |
| 5 | 321 | A magazine costs half as much as a book. The book costs $4. A… | 1 | 0 / 8 / 8 | base 最多未给出可判答案（3/8） | 68 |
| 6 | 907 | Sarah has 9 books and Joseph had twice the number of Sarah’s… | 16 | 0 / 8 / 8 | base 最多未给出可判答案（2/8） | 71 |

建议 qid 917：step100 8/8、step200 8/8，base 最多未给出可判答案（2/8），代表回答最短 54 token。

## 001 仅 step200 对（84 题）

> 满足 5/8 的题不足 6 道，下表放宽到 3/8（错的一侧仍为 0/8，归属不变）。

| # | qid | 题面 | 金标准 | base / step100 / step200 | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 437 | Sitti and Juris bought 34 and 22 oranges, respectively. If… | 7 | 0 / 0 / 6 | base 多数未给出可判答案（6/8）；step100 多数算成 8（7/8） | 100 |
| ⭐2 | 595 | Jerry is twice as old as he was 5 years ago. How old will… | 13 | 0 / 0 / 4 | base 最多算成 _, Jerry（1/8）；step100 最多算成 23（3/8） | 94 |
| 3 | 656 | Mike's teacher, leaves as homework the reading of a 200-page… | 10 | 0 / 0 / 4 | base 最多算成 200 - 100 = 100 …（1/8）；step100 多数算成 20（6/8） | 118 |
| 4 | 582 | Juan asked his neighbor, Herb, how much his house was worth.… | 129200 | 0 / 0 / 4 | base 最多未给出可判答案（3/8）；step100 最多算成 126,400（1/8） | 148 |
| 5 | 227 | Chad ordered a build-your-own burrito for lunch.  The base… | 9 | 0 / 0 / 4 | base 最多算成 His order totals…（1/8）；step100 最多未给出可判答案（3/8） | 167 |
| 6 | 568 | Three teenagers are playing soccer on the weekend. Richie,… | 175 | 0 / 0 / 3 | base 最多未给出可判答案（3/8）；step100 最多算成 185（2/8） | 106 |

建议 qid 437：step200 6/8，base 多数未给出可判答案（6/8）；step100 多数算成 8（7/8），代表回答最短 100 token。

## 010 仅 step100 对（67 题）

> 满足 5/8 的题不足 6 道，下表放宽到 3/8（错的一侧仍为 0/8，归属不变）。

| # | qid | 题面 | 金标准 | base / step100 / step200 | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 477 | Nine of the kids in Gina's class are allergic to dairy, 6 are… | 20 | 0 / 6 / 0 | base 多数未给出可判答案（5/8）；step200 多数算成 17（5/8） | 140 |
| ⭐2 | 466 | Becky bought 20 apples for 45 cents each and received a $1… | 1 | 0 / 6 / 0 | base 最多算成 Kelly paid 20 ap…（1/8）；step200 多数算成 100（4/8） | 168 |
| 3 | 791 | A train has 172 people traveling on it. At the first stop 47… | 100 | 0 / 5 / 0 | base 多数未给出可判答案（5/8）；step200 最多算成 90（2/8） | 143 |
| 4 | 971 | Robert is building a 15 foot long, 10 foot wide, rectangular… | 100 | 0 / 4 / 0 | base 最多未给出可判答案（3/8）；step200 多数算成 50（8/8） | 86 |
| 5 | 433 | 15 gallons of gas were equally divided into 5 different… | 6 | 0 / 4 / 0 | base 最多算成 Josey needed 3.7…（1/8）；step200 多数算成 0.75（5/8） | 135 |
| 6 | 394 | Wendy wants to place 20 more than double the number of books… | 92 | 0 / 3 / 0 | base 多数未给出可判答案（4/8）；step200 最多算成 32（2/8） | 117 |

建议 qid 477：step100 6/8，base 多数未给出可判答案（5/8）；step200 多数算成 17（5/8），代表回答最短 140 token。

## 000 三阶段全错（157 题）

| # | qid | 题面 | 金标准 | base / step100 / step200 | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 956 | Robyn sends sixteen emails a day. Seven are work emails, and… | 1 | 0 / 0 / 0 | base 多数未给出可判答案（6/8）；step100 多数算成 3（7/8）；step200 多数算成 3（7/8） | 60 |
| ⭐2 | 855 | I am three years younger than my brother, and I am 2 years… | 13 | 0 / 0 / 0 | base 多数未给出可判答案（6/8）；step100 多数未给出可判答案（8/8）；step200 多数未给出可判答案（5/8） | 92 |
| 3 | 135 | Brian's friend Bobby has 5 fewer than 3 times as many video… | 40 | 0 / 0 / 0 | base 最多未给出可判答案（2/8）；step100 多数算成 55（8/8）；step200 多数算成 55（8/8） | 55 |
| 4 | 858 | A plague infects ten people. Every day, each infected person… | 3430 | 0 / 0 / 0 | base 多数未给出可判答案（4/8）；step100 多数算成 190（7/8）；step200 多数算成 190（6/8） | 40 |
| 5 | 932 | Maria invited 4 of her friends over for a water balloon fight… | 24 | 0 / 0 / 0 | base 多数未给出可判答案（6/8）；step100 最多算成 21（3/8）；step200 多数算成 21（8/8） | 42 |
| 6 | 802 | Bubbles collects stuffed animals. She has three stuffed… | 6 | 0 / 0 / 0 | base 多数未给出可判答案（4/8）；step100 多数算成 4（6/8）；step200 多数算成 4（6/8） | 37 |

建议 qid 956：base 多数未给出可判答案（6/8）；step100 多数算成 3（7/8）；step200 多数算成 3（7/8），代表回答最短 60 token。step100、step200 的错法完全一致，说明是共同的推理缺口。
