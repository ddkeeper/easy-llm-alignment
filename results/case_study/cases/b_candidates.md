# 组 B：step200 三方候选案例

筛选口径：属于该格（✓ 的模型都答对过、✗ 的模型 0/8），且对的一侧每题至少 5/8 条对；不足 6 道时依次放宽到 3/8、2/8。
排序：对的一侧最差那条降序，其次代表回答总长度升序；全错格按错法集中度排。
⭐ 是建议优先看的题，理由写在小节末尾。

## 011 仅 question_only 错（56 题）

> 满足 5/8 的题不足 6 道，下表放宽到 3/8（错的一侧仍为 0/8，归属不变）。

| # | qid | 题面 | 金标准 | question_only / r1_zero / three_shot | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 6 | Toulouse has twice as many sheep as Charleston. Charleston… | 260 | 0 / 8 / 6 | question_only 多数算成 140（7/8） | 93 |
| ⭐2 | 535 | Nick had twice as many candies as George. Then George ate 5… | 16 | 0 / 6 / 5 | question_only 多数算成 11（5/8） | 72 |
| 3 | 507 | Janet takes two bus trips five days a week. If each bus trip… | 2 | 0 / 4 / 8 | question_only 最多算成 -15.60（2/8） | 101 |
| 4 | 666 | Rayna has 60 more dollars than Kassidy, and Kassidy has 3/4… | 120 | 0 / 4 / 4 | question_only 最多算成 70（3/8） | 128 |
| 5 | 308 | A tub of ice cream costing $13 is now sold at $11. A packet… | 6 | 0 / 5 / 4 | question_only 最多算成 4（1/8） | 117 |
| 6 | 256 | Brady is counting the money in his piggy bank. He has 100… | 45 | 0 / 4 / 6 | question_only 最多算成 51（3/8） | 145 |

建议 qid 6：r1_zero 8/8、three_shot 6/8，question_only 多数算成 140（7/8），代表回答最短 93 token。

## 001 仅 three_shot 对（38 题）

> 满足 5/8 的题不足 6 道，下表放宽到 2/8（错的一侧仍为 0/8，归属不变）。

| # | qid | 题面 | 金标准 | question_only / r1_zero / three_shot | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 37 | John plans to sell all his toys and use the money to buy… | 2 | 0 / 0 / 3 | question_only 最多算成 8（2/8）；r1_zero 最多未给出可判答案（3/8） | 154 |
| ⭐2 | 702 | Gissela, Gordy, and Gary are truck drivers.  Gissela has a… | 2800 | 0 / 0 / 3 | question_only 最多算成 19,200（2/8）；r1_zero 最多未给出可判答案（3/8） | 199 |
| 3 | 101 | Solo has to read 4 pages from his Science textbook, 20 pages… | 6 | 0 / 0 / 2 | question_only 最多算成 10.25（2/8）；r1_zero 最多算成 9.75（2/8） | 91 |
| 4 | 497 | Paul is driving a car twice a day: in the morning, and in the… | 112 | 0 / 0 / 2 | question_only 多数算成 448（5/8）；r1_zero 多数算成 224（4/8） | 99 |
| 5 | 245 | There are 4 snails in one aquarium and 32 snails in another… | 7 | 0 / 0 / 2 | question_only 最多算成 14（3/8）；r1_zero 多数算成 14（6/8） | 111 |
| 6 | 578 | Diane gave a number train a starting value of 20. This… | 48 | 0 / 0 / 2 | question_only 最多算成 -120（2/8）；r1_zero 最多算成 -6（3/8） | 117 |

建议 qid 37：three_shot 3/8，question_only 最多算成 8（2/8）；r1_zero 最多未给出可判答案（3/8），代表回答最短 154 token。

人工复核：qid 37 的 3 条「对」都算错了题（两条把 $35 + $5 再除以 $15 得 2.67、取整成 2，一条算 $30 / $15 = 2），都不是「13 套卖掉 11 套」的正解，不采用；这一格选 qid 702。

## 100 仅 question_only 对（28 题）

> 满足 5/8 的题不足 6 道，下表放宽到 2/8（错的一侧仍为 0/8，归属不变）。

| # | qid | 题面 | 金标准 | question_only / r1_zero / three_shot | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 161 | Anakin and Locsin went to the beach today. Anakin caught 10… | 32 | 6 / 0 / 0 | r1_zero 多数算成 24（5/8）；three_shot 多数算成 24（6/8） | 196 |
| ⭐2 | 697 | Great Grandma Jones has three children.  And each of her… | 27 | 5 / 0 / 0 | r1_zero 最多未给出可判答案（2/8）；three_shot 最多未给出可判答案（3/8） | 121 |
| 3 | 508 | The farm has 30 cows and the zoo has 20 sheep.  The zoo has… | 120 | 5 / 0 / 0 | r1_zero 最多算成 60（2/8）；three_shot 最多算成 50（3/8） | 166 |
| 4 | 392 | Tim decides to cancel his cable subscription and get… | 34 | 2 / 0 / 0 | r1_zero 最多未给出可判答案（2/8）；three_shot 最多算成 12（1/8） | 169 |
| 5 | 552 | A marketing company pays its employees on a commission-based… | 450 | 2 / 0 / 0 | r1_zero 多数算成 550（4/8）；three_shot 多数算成 550（5/8） | 180 |
| 6 | 212 | Gary likes to walk around the edge of the local park, which… | 5 | 2 / 0 / 0 | r1_zero 多数算成 3（7/8）；three_shot 多数算成 3（5/8） | 197 |

建议 qid 161：question_only 6/8，r1_zero 多数算成 24（5/8）；three_shot 多数算成 24（6/8），代表回答最短 196 token。r1_zero、three_shot 的错法完全一致，说明是共同的推理缺口。

## 000 三方全错（121 题）

| # | qid | 题面 | 金标准 | question_only / r1_zero / three_shot | 错的一侧 | 代表回答 |
|---|---|---|---|---|---|---|
| ⭐1 | 956 | Robyn sends sixteen emails a day. Seven are work emails, and… | 1 | 0 / 0 / 0 | question_only 多数算成 3（4/8）；r1_zero 多数算成 3（7/8）；three_shot 多数算成 3（8/8） | 104 |
| ⭐2 | 779 | The Llesis family drove and hiked 6 hours to their vacation… | 255 | 0 / 0 / 0 | question_only 多数算成 330（7/8）；r1_zero 多数算成 330（6/8）；three_shot 多数算成 330（6/8） | 165 |
| 3 | 135 | Brian's friend Bobby has 5 fewer than 3 times as many video… | 40 | 0 / 0 / 0 | question_only 多数算成 55（4/8）；r1_zero 多数算成 55（8/8）；three_shot 多数算成 55（6/8） | 71 |
| 4 | 802 | Bubbles collects stuffed animals. She has three stuffed… | 6 | 0 / 0 / 0 | question_only 多数算成 4（7/8）；r1_zero 多数算成 4（6/8）；three_shot 多数算成 4（5/8） | 86 |
| 5 | 525 | Heather bought a jumbo bag of raisins with 27 cups of raisins… | 12 | 0 / 0 / 0 | question_only 多数算成 36（7/8）；r1_zero 多数算成 36（5/8）；three_shot 多数算成 36（6/8） | 122 |
| 6 | 186 | Russell works at a pet store and is distributing straw among… | 5 | 0 / 0 / 0 | question_only 最多算成 1（3/8）；r1_zero 多数未给出可判答案（7/8）；three_shot 多数未给出可判答案（7/8） | 225 |

建议 qid 956：question_only 多数算成 3（4/8）；r1_zero 多数算成 3（7/8）；three_shot 多数算成 3（8/8），代表回答最短 104 token。三方的错法完全一致，说明是共同的推理缺口。
