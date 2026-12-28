# 汇总统计
| ID | hit@5 | hit@10 | mrr@10 | 耗时平均数 | 耗时中位数 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 60.0% | 60.0% | 0.323 | 13.5 | 7.6 | 12.2 | 0.0 | 0.0 | 0.0 |
| Vector | 50.0% | 50.0% | 0.383 | 58.3 | 45.7 | 0.0 | 53.7 | 0.0 | 0.0 |
| Hybrid + Glossary | 90.0% | 90.0% | 0.770 | 35.0 | 39.2 | 8.3 | 25.3 | 0.1 | 0.0 |
| Hybrid + Glossary + Rerank | 90.0% | 90.0% | 0.900 | 10387.9 | 10352.1 | 18.9 | 201.8 | 0.1 | 10163.5 |
---
# BM25
| case_id | 首次命中排名 | hit@5 | hit@10 | rr | top1 chunk | 总耗时 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| slang-kalos-laser | None | NO | NO | 0.000 | skill_bishop#42 | 12.6 | 11.5 | 0.0 | 0.0 | 0.0 |
| slang-kalos-jump | 3 | YES | YES | 0.333 | kalos#4 | 1.6 | 0.4 | 0.0 | 0.0 | 0.0 |
| slang-bm-jail | 1 | YES | YES | 1.000 | black-mage#5 | 1.2 | 0.5 | 0.0 | 0.0 | 0.0 |
| slang-il-bolt | None | NO | NO | 0.000 | utility-related#6 | 62.3 | 58.9 | 0.0 | 0.0 | 0.0 |
| xlang-bishop-revive | None | NO | NO | 0.000 | patch-271#22 | 2.6 | 1.4 | 0.0 | 0.0 | 0.0 |
| xlang-paladin-iframe | 5 | YES | YES | 0.200 | utility-related#5 | 18.3 | 17.2 | 0.0 | 0.0 | 0.0 |
| xlang-shadower-smoke | None | NO | NO | 0.000 | utility-related#8 | 12.7 | 11.4 | 0.0 | 0.0 | 0.0 |
| exact-flame-abyssal | 1 | YES | YES | 1.000 | flame-additional-options#16 | 1.9 | 0.8 | 0.0 | 0.0 | 0.0 |
| exact-sonic-blow | 5 | YES | YES | 0.200 | utility-related#7 | 1.6 | 0.8 | 0.0 | 0.0 | 0.0 |
| noise-bm-bind | 2 | YES | YES | 0.500 | utility-related#3 | 20.4 | 19.5 | 0.0 | 0.0 | 0.0 |
---
# Vector
| case_id | 首次命中排名 | hit@5 | hit@10 | rr | top1 chunk | 总耗时 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| slang-kalos-laser | None | NO | NO | 0.000 | skill_paladin#55 | 101.9 | 0.0 | 100.4 | 0.0 | 0.0 |
| slang-kalos-jump | None | NO | NO | 0.000 | skill_mercedes#80 | 24.6 | 0.0 | 23.3 | 0.0 | 0.0 |
| slang-bm-jail | 1 | YES | YES | 1.000 | black-mage#5 | 82.6 | 0.0 | 81.2 | 0.0 | 0.0 |
| slang-il-bolt | None | NO | NO | 0.000 | skill_arch-mage-ice-lightning-#27 | 136.3 | 0.0 | 135.2 | 0.0 | 0.0 |
| xlang-bishop-revive | 2 | YES | YES | 0.500 | skill_bishop#10 | 78.5 | 0.0 | 77.3 | 0.0 | 0.0 |
| xlang-paladin-iframe | 3 | YES | YES | 0.333 | utility-related#5 | 55.4 | 0.0 | 20.9 | 0.0 | 0.0 |
| xlang-shadower-smoke | None | NO | NO | 0.000 | skill_dual-blade#14 | 24.1 | 0.0 | 22.9 | 0.0 | 0.0 |
| exact-flame-abyssal | 1 | YES | YES | 1.000 | flame-additional-options#5 | 21.4 | 0.0 | 20.0 | 0.0 | 0.0 |
| exact-sonic-blow | 1 | YES | YES | 1.000 | skill_shadower#63 | 36.1 | 0.0 | 34.4 | 0.0 | 0.0 |
| noise-bm-bind | None | NO | NO | 0.000 | skill_kinesis#45 | 22.3 | 0.0 | 21.0 | 0.0 | 0.0 |
---
# Hybrid + Glossary
| case_id | 首次命中排名 | hit@5 | hit@10 | rr | top1 chunk | 总耗时 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| slang-kalos-laser | 1 | YES | YES | 1.000 | kalos#5 | 48.5 | 14.9 | 32.1 | 0.0 | 0.0 |
| slang-kalos-jump | 1 | YES | YES | 1.000 | kalos#5 | 43.9 | 2.3 | 40.1 | 0.1 | 0.0 |
| slang-bm-jail | 1 | YES | YES | 1.000 | black-mage#5 | 28.6 | 3.0 | 24.2 | 0.0 | 0.0 |
| slang-il-bolt | 1 | YES | YES | 1.000 | skill_arch-mage-ice-lightning-#86 | 40.8 | 15.5 | 23.5 | 0.1 | 0.0 |
| xlang-bishop-revive | 5 | YES | YES | 0.200 | utility-related#5 | 28.7 | 1.7 | 25.4 | 0.0 | 0.0 |
| xlang-paladin-iframe | 2 | YES | YES | 0.500 | utility-related#5 | 41.8 | 14.9 | 25.3 | 0.1 | 0.0 |
| xlang-shadower-smoke | None | NO | NO | 0.000 | skill_dual-blade#14 | 39.3 | 12.7 | 25.1 | 0.0 | 0.0 |
| exact-flame-abyssal | 1 | YES | YES | 1.000 | flame-additional-options#5 | 20.4 | 1.0 | 18.1 | 0.1 | 0.0 |
| exact-sonic-blow | 1 | YES | YES | 1.000 | skill_shadower#86 | 19.5 | 1.1 | 17.1 | 0.0 | 0.0 |
| noise-bm-bind | 1 | YES | YES | 1.000 | black-mage#3 | 39.0 | 15.7 | 21.9 | 0.1 | 0.0 |
---
# Hybrid + Glossary + Rerank
| case_id | 首次命中排名 | hit@5 | hit@10 | rr | top1 chunk | 总耗时 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| slang-kalos-laser | 1 | YES | YES | 1.000 | kalos#8 | 9420.3 | 13.8 | 49.3 | 0.1 | 9355.4 |
| slang-kalos-jump | 1 | YES | YES | 1.000 | kalos#5 | 12499.4 | 8.7 | 347.0 | 0.1 | 12125.5 |
| slang-bm-jail | 1 | YES | YES | 1.000 | black-mage#5 | 14233.5 | 11.7 | 260.8 | 0.0 | 13958.7 |
| slang-il-bolt | 1 | YES | YES | 1.000 | skill_arch-mage-ice-lightning-#65 | 8097.0 | 58.0 | 214.5 | 0.1 | 7819.8 |
| xlang-bishop-revive | 1 | YES | YES | 1.000 | skill_bishop#34 | 11914.1 | 4.9 | 234.2 | 0.1 | 11673.1 |
| xlang-paladin-iframe | 1 | YES | YES | 1.000 | skill_paladin#37 | 8109.5 | 22.2 | 143.1 | 0.0 | 7942.6 |
| xlang-shadower-smoke | None | NO | NO | 0.000 | skill_shadower#24 | 7668.2 | 16.4 | 188.7 | 0.0 | 7461.6 |
| exact-flame-abyssal | 1 | YES | YES | 1.000 | flame-additional-options#16 | 10909.3 | 1.4 | 170.0 | 0.1 | 10735.8 |
| exact-sonic-blow | 1 | YES | YES | 1.000 | skill_shadower#63 | 9794.9 | 1.2 | 139.2 | 0.0 | 9653.1 |
| noise-bm-bind | 1 | YES | YES | 1.000 | black-mage#3 | 11233.1 | 50.8 | 271.4 | 0.1 | 10909.4 |