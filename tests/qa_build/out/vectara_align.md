# vectara 공식 절 → clean_text 범위 찾기 비교

질문 2058개(사용), 문서 388편

| 방법 | 찾음 | 절 재현율(중앙) | 정밀도(중앙) | 길이비 적정(0.7~1.5) | 정답 낱말 포함(중앙) | 정답 포함 0.8 미만 |
|---|---|---|---|---|---|---|
| NG5 | 2054 (99.8%) | 1.000 | 0.977 | 84.6% | 0.889 | 604 |
| NG8 | 2053 (99.8%) | 1.000 | 0.995 | 95.2% | 0.882 | 624 |
| NG12 | 2046 (99.4%) | 1.000 | 0.997 | 96.6% | 0.882 | 624 |
| HEAD | 1817 (88.3%) | 1.000 | 0.998 | 93.8% | 0.889 | 517 |
| HEAD+NG5 | 2054 (99.8%) | 1.000 | 0.996 | 92.5% | 0.882 | 622 |
| HEAD+NG8 | 2054 (99.8%) | 1.000 | 0.996 | 93.6% | 0.882 | 626 |
| HEAD+NG12 | 2050 (99.6%) | 1.000 | 0.997 | 93.6% | 0.882 | 623 |

HEAD와 NG8이 둘 다 찾은 질문 1816개 중 범위 문단이 50% 이상 겹침 1732개

## 실패 예시

- NG8:
  - 5743bbb5 2408.11878v2 `"## Train:\n\n- Recommended Action Reason: The recommended trading action is 'Buy'. This can "`
  - b54940c9 2408.11878v2 `"## Train:\n\n- Recommended Action Reason: The recommended trading action is 'Buy'. This can "`
  - 6bcbff0a 2410.17708v2 `'## AUTHOR CONTRIBUTIONS\n\nConceptualization, A.S.; methodology, A.S..; investigation, A.S.,'`
  - 8505f230 2411.14884v3 `'### 4.1 Nominal instance generation\n\nWe first set $n=30$ and generated 10 i.i.d. symmetric'`
  - a59801c6 2412.00710v2 `'### 7.2.3 Consistency of $\\hat{s}_{c_{i}}$\n\nAs $k \\rightarrow \\infty$, the variance $\\oper'`
- HEAD:
  - f0eb092f 2401.06326v4 `'#### Abstract\n\nWe study the optimal linear prediction of a random function that takes valu'`
  - 53ea5416 2401.06326v4 `'#### Abstract\n\nWe study the optimal linear prediction of a random function that takes valu'`
  - c35f4948 2401.07294v4 `'# Appendices\n## A Additional Comments on Metamodel Standard Errors\n\nWhen analyzing the ind'`
  - 0c1eac54 2401.11899v3 `'# D Independence of all but bounded invariance \n\nFirst, a mechanism selecting the random s'`
  - c33827b9 2401.11899v3 `'#### Abstract\n\nIn the problem of allocating indivisible objects via lottery, a social plan'`
  - 8a7b90a0 2401.12638v7 `'#### Abstract\n\nAdhesive and quasiadhesive categories provide a general framework for the s'`
- HEAD+NG8:
  - 5743bbb5 2408.11878v2 `"## Train:\n\n- Recommended Action Reason: The recommended trading action is 'Buy'. This can "`
  - b54940c9 2408.11878v2 `"## Train:\n\n- Recommended Action Reason: The recommended trading action is 'Buy'. This can "`
  - 6bcbff0a 2410.17708v2 `'## AUTHOR CONTRIBUTIONS\n\nConceptualization, A.S.; methodology, A.S..; investigation, A.S.,'`
  - a59801c6 2412.00710v2 `'### 7.2.3 Consistency of $\\hat{s}_{c_{i}}$\n\nAs $k \\rightarrow \\infty$, the variance $\\oper'`