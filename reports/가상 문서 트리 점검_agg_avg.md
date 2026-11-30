# 가상 문서 트리·검색 점검 (2026-11-24, 최종안 그대로)

가상 문서 = 실제 Qasper 논문 절·소설 장을 이어 붙인 글(정답 경계·계층을 앎). 최종안: 문장 단위 + 라운드 트리 + 잎 200 + 같은 비중 경로 점수 + 칸 평균 우선순위.
- **절과 거의 같은 칸**: 정답 절과 겹침 비율(Jaccard) ≥ 0.9인 칸이 트리 어딘가에 있음. **정확히 같은 칸**: ≥ 0.98.
- **경계 = 칸 시작**: 정답 경계에서 시작하는 칸(어느 단계든)이 있음. **경계가 잎 안**: 경계를 가운데 품은 잎(두 절이 섞인 잎)이 있음.

## 1. 트리: 정답 구조를 되찾나

| 시험 | 정답 절 수 | 절과 거의 같은 칸(≥0.9) | 정확히 같은 칸(≥0.98) | 절 겹침 평균 | 경계 = 칸 시작 | 경계가 잎 안(섞임) | 윗단계 묶음(논문) ≥0.9 |
|---|---|---|---|---|---|---|---|
| T1 서로 다른 논문 6절 | 180 | 79% | 69% | 0.93 | 89% | 11% | – |
| T2 논문 3편 × 3절 | 270 | 57% | 43% | 0.86 | 78% | 22% | 34% (평균 0.79) |
| T3 짧은 절 포함 | 180 | 78% | 67% | 0.93 | 85% | 15% | – |
| T4 제목 삭제(T1) | 180 | 73% | 62% | 0.91 | 93% | 7% | – |
| T4 제목 삭제(T2) | 270 | 37% | 27% | 0.78 | 71% | 29% | 50% (평균 0.84) |
| T5 소설 5장 | 50 | 42% | 38% | 0.80 | 88% | 12% | – |

- T3 짧은 절(1~2문장)이 따로 칸으로 남은 비율(≥0.9): **67%**, 겹침 평균 0.87

## 2. 검색: 원래 질문으로 정답 절을 찾나

| 시험 | 예산 | 질문 수 | 근거 회수 | 예산 중 정답 절 | 예산 중 정답 논문 | 담은 칸 수 |
|---|---|---|---|---|---|---|
| T1 | 1024 | 16 | 87.5 | 31% | 31% | 6.4 |
| T1 | 2048 | 16 | 100.0 | 18% | 18% | 2.7 |
| T2 | 1024 | 28 | 73.2 | 22% | 52% | 7.5 |
| T2 | 2048 | 28 | 98.2 | 15% | 39% | 5.1 |

## 3. 예시 트리(각 시험 첫 문서). ★ = 정답 절 시작에서 시작하는 칸, [정답 절 번호]


### T1

```
★ [  1920토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
  ★ [   630토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
    ★ [   410토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
      ★ [   370토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
        ★ [   318토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
          ★ [     7토큰, 잎] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
            [   311토큰, 2자식] Figure FIGREF15 shows the distribution of word counts in the overall corpus. The power-law
              [    35토큰, 잎] Figure FIGREF15 shows the distribution of word counts in the overall corpus. The power-law
              [   276토큰, 2자식] To check whether this law depends on city size, we fitted the same distribution for the in
                [   255토큰, 2자식] To check whether this law depends on city size, we fitted the same distribution for the in
                  [   129토큰, 잎] To check whether this law depends on city size, we fitted the same distribution for the in
                  [   126토큰, 잎] The values obtained for the Zipf exponent are in line with the theoretical bounds 1.6-2.4
                [    21토큰, 잎] This suggests that the carrying medium has a huge impact on the exact values of the parame
          [    52토큰, 잎] The Zipf exponent measured in the overall corpus is also much lower than the INLINEFORM0 f
        [    40토큰, 잎] Because most observations so far hold only for books or corpora that contain longer texts
    ★ [   220토큰, 2자식] Classical Machine Learning Models Every classical model was considered on the condition it
  ★ [  1290토큰, 2자식] Impact and conclusion The importance of the recovery concept in the design of mental healt
    ★ [   252토큰, 2자식] Impact and conclusion The importance of the recovery concept in the design of mental healt
      ★ [   250토큰, 2자식] Impact and conclusion The importance of the recovery concept in the design of mental healt
        ★ [     4토큰, 잎] Impact and conclusion The importance of the recovery concept in the design of mental healt
          [   246토큰, 2자식] The importance of the recovery concept in the design of mental health services has recentl
      ★ [     2토큰, 잎] Conclusion In this paper we investigate whether linguistic input features are beneficial t
      [  1038토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
        [   947토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
          [   306토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
            [    62토큰, 잎] In this paper we investigate whether linguistic input features are beneficial to neural ma
            [   244토큰, 2자식] We empirically test the inclusion of various linguistic features, including lemmas, part-o
        ★ [   641토큰, 2자식] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
          ★ [    38토큰, 잎] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
            [   603토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
              [   264토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                [   262토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                  [    57토큰, 잎] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                  [   205토큰, 잎] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
              ★ [     2토큰, 잎] Models We compare both traditional baselines using bag-of-words (BOW) as features on Logis
              [   339토큰, 2자식] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
                [    74토큰, 잎] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
                [   265토큰, 2자식] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
                  [    30토큰, 잎] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
                  [   235토큰, 2자식] We test different models, namely single task single language (STSL), single task multiling
```
(이하 생략)
정답 절: [1] Zipf's law on Twitter Figure FIGREF15 shows t…(1903.043) / [2] Classical Machine Learning Models Every class…(2003.074) / [3] Impact and conclusion The importance of the r…(1906.010) / [4] Conclusion In this paper we investigate wheth…(1606.028) / [5] DNN, BLSTM and TDNN-LSTM The deep learning mo…(1804.053) / [6] Models We compare both traditional baselines…(1908.110)

### T2

```
★ [  2845토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
  ★ [   984토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
    ★ [   583토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
      ★ [   433토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
        ★ [   295토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
          ★ [    91토큰, 잎] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
            [   204토큰, 2자식] Given an input statement, classify it to one of the three categories: NC (no condition) if
          [   138토큰, 잎] This allows us to make clear comparison to prior work e.g. by Wenzina and Kaiser BIBREF4 .
      ★ [   150토큰, 잎] Gold Standard Datasets We use three medical guidelines documents to create gold standard d
      [   401토큰, 2자식] Note that candidate sentences do not always include a modifier such as "if" or "in". For e
        [    73토큰, 잎] Note that candidate sentences do not always include a modifier such as "if" or "in". For e
        [   328토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
          [   283토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
            [   202토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
            [    81토큰, 잎] We also annotated the type of sentences based on their semantics: We classified them into
        ★ [    45토큰, 잎] Model Performance Hypertension, asthma, and rhinosinusitis guidelines and gold standard da
    [  1861토큰, 2자식] The asthma corpus was investigated previously by BIBREF4 . We extracted candidate statemen
      [    12토큰, 잎] The asthma corpus was investigated previously by BIBREF4 . We extracted candidate statemen
      [  1849토큰, 2자식] We extracted candidate statements by applying aforementioned regex on POS tags. Hypertensi
        [  1223토큰, 2자식] We extracted candidate statements by applying aforementioned regex on POS tags. Hypertensi
          [   244토큰, 2자식] We extracted candidate statements by applying aforementioned regex on POS tags. Hypertensi
          [   979토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
            [   314토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
              [   148토큰, 잎] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
              [   166토큰, 잎] To collect the tweets that were used to construct the dataset we relied on the Twitter str
            [   665토큰, 2자식] The latter subset is biased towards information in the interest of the corporation such as
              [    24토큰, 잎] The latter subset is biased towards information in the interest of the corporation such as
              [   641토큰, 2자식] To account for the different distribution of entities in the tweets collected by SNCF we i
                [    97토큰, 잎] To account for the different distribution of entities in the tweets collected by SNCF we i
              ★ [   544토큰, 2자식] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
                ★ [   315토큰, 2자식] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
                  ★ [   290토큰, 2자식] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
                    ★ [    79토큰, 잎] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
                      [   211토큰, 2자식] Submission 1 BIBREF2 The system relies on a recurrent neural network (RNN). More precisely
                    [    25토큰, 잎] In addition, they employ an existing pattertn mining NER system (mXS) which is not trained
                  [   229토큰, 2자식] The addition of the system's results in improving the recall at the expense of precision.
      ★ [   626토큰, 2자식] Results Table TABREF22 presents the ranking of the systems with respect to their F1-score
        ★ [     2토큰, 잎] Results Table TABREF22 presents the ranking of the systems with respect to their F1-score
          [   624토큰, 2자식] Table TABREF22 presents the ranking of the systems with respect to their F1-score as well
            [   118토큰, 잎] Table TABREF22 presents the ranking of the systems with respect to their F1-score as well
```
(이하 생략)
정답 절: [1] Condition-Action Extraction Medical guideline…(1706.042) / [2] Gold Standard Datasets We use three medical g…(1706.042) / [3] Model Performance Hypertension, asthma, and r…(1706.042) / [4] The Released Dataset For the purposes of the…(1707.075) / [5] Description of the Systems Overall, the resul…(1707.075) / [6] Results Table TABREF22 presents the ranking o…(1707.075) / [7] Single Document Summarization After generatin…(1805.045) / [8] Multi-Document/Domain-Specific Summarization…(1805.045) / [9] Domain-Specific Single Document Summarization…(1805.045)

### T3

```
★ [  1747토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
  ★ [   630토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
    ★ [   410토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
      ★ [   370토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
        ★ [   318토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
          ★ [     7토큰, 잎] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
            [   311토큰, 2자식] Figure FIGREF15 shows the distribution of word counts in the overall corpus. The power-law
              [    35토큰, 잎] Figure FIGREF15 shows the distribution of word counts in the overall corpus. The power-law
              [   276토큰, 2자식] To check whether this law depends on city size, we fitted the same distribution for the in
                [   255토큰, 2자식] To check whether this law depends on city size, we fitted the same distribution for the in
                  [   129토큰, 잎] To check whether this law depends on city size, we fitted the same distribution for the in
                  [   126토큰, 잎] The values obtained for the Zipf exponent are in line with the theoretical bounds 1.6-2.4
                [    21토큰, 잎] This suggests that the carrying medium has a huge impact on the exact values of the parame
          [    52토큰, 잎] The Zipf exponent measured in the overall corpus is also much lower than the INLINEFORM0 f
        [    40토큰, 잎] Because most observations so far hold only for books or corpora that contain longer texts
    ★ [   220토큰, 2자식] Classical Machine Learning Models Every classical model was considered on the condition it
  ★ [  1117토큰, 2자식] Impact and conclusion The importance of the recovery concept in the design of mental healt
    ★ [    77토큰, 잎] Impact and conclusion The importance of the recovery concept in the design of mental healt
    ★ [  1040토큰, 2자식] Conclusion In this paper we investigate whether linguistic input features are beneficial t
      ★ [     2토큰, 잎] Conclusion In this paper we investigate whether linguistic input features are beneficial t
        [  1038토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
          [   947토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
            [   306토큰, 2자식] In this paper we investigate whether linguistic input features are beneficial to neural ma
              [    62토큰, 잎] In this paper we investigate whether linguistic input features are beneficial to neural ma
              [   244토큰, 2자식] We empirically test the inclusion of various linguistic features, including lemmas, part-o
          ★ [   641토큰, 2자식] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
            ★ [    38토큰, 잎] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
              [   603토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                [   264토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                  [   262토큰, 2자식] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                    [    57토큰, 잎] Models F-1,2 are respectively for regular DNN and multi-target, LibriSpeech phonemes and v
                    [   205토큰, 잎] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
                ★ [     2토큰, 잎] Models We compare both traditional baselines using bag-of-words (BOW) as features on Logis
                [   339토큰, 2자식] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
                  [    74토큰, 잎] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
                  [   265토큰, 2자식] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
                    [    30토큰, 잎] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
                    [   235토큰, 2자식] We test different models, namely single task single language (STSL), single task multiling
          [    91토큰, 잎] We initialize the cross-stitch unit to imbalanced, set the standard deviation of the Gauss
```
정답 절: [1] Zipf's law on Twitter Figure FIGREF15 shows t…(1903.043) / [2] Classical Machine Learning Models Every class…(2003.074) / [3] Impact and conclusion The importance of the r…(1906.010) / [4] Conclusion In this paper we investigate wheth…(1606.028) / [5] DNN, BLSTM and TDNN-LSTM The deep learning mo…(1804.053) / [6] Models We compare both traditional baselines…(1908.110)

### T4-T2

```
★ [  2795토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
  ★ [   971토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
    ★ [   573토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
      ★ [   428토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
        ★ [   290토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
          ★ [    86토큰, 잎] Medical guidelines’ condition-action statements provide information to determine "what to
            [   204토큰, 2자식] Given an input statement, classify it to one of the three categories: NC (no condition) if
          [   138토큰, 잎] This allows us to make clear comparison to prior work e.g. by Wenzina and Kaiser BIBREF4 .
      ★ [   145토큰, 잎] We use three medical guidelines documents to create gold standard datasets. They provide s
      [   398토큰, 2자식] Note that candidate sentences do not always include a modifier such as "if" or "in". For e
        [    73토큰, 잎] Note that candidate sentences do not always include a modifier such as "if" or "in". For e
        [   325토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
          [   283토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
            [   202토큰, 2자식] The annotation of the guidelines text (the next step), focused on determining whether ther
            [    81토큰, 잎] We also annotated the type of sentences based on their semantics: We classified them into
        ★ [    42토큰, 잎] Hypertension, asthma, and rhinosinusitis guidelines and gold standard datasets were applie
    [  1824토큰, 2자식] The asthma corpus was investigated previously by BIBREF4 . We extracted candidate statemen
      [    12토큰, 잎] The asthma corpus was investigated previously by BIBREF4 . We extracted candidate statemen
      [  1812토큰, 2자식] We extracted candidate statements by applying aforementioned regex on POS tags. Hypertensi
        [   244토큰, 2자식] We extracted candidate statements by applying aforementioned regex on POS tags. Hypertensi
        [  1568토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
          [   431토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
            [   334토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
              [   310토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
                [   144토큰, 잎] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
                [   166토큰, 잎] To collect the tweets that were used to construct the dataset we relied on the Twitter str
              [    24토큰, 잎] The latter subset is biased towards information in the interest of the corporation such as
            [    97토큰, 잎] To account for the different distribution of entities in the tweets collected by SNCF we i
        ★ [  1137토큰, 2자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
          ★ [   657토큰, 2자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
            ★ [   539토큰, 2자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
              ★ [   310토큰, 2자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
                ★ [   285토큰, 2자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
                  ★ [    74토큰, 잎] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
                    [   211토큰, 2자식] Submission 1 BIBREF2 The system relies on a recurrent neural network (RNN). More precisely
                  [    25토큰, 잎] In addition, they employ an existing pattertn mining NER system (mXS) which is not trained
                [   229토큰, 2자식] The addition of the system's results in improving the recall at the expense of precision.
            ★ [   118토큰, 잎] Table TABREF22 presents the ranking of the systems with respect to their F1-score as well
          ★ [   480토큰, 2자식] After generating summary from a particular model, our aim is to compute summaries through
            ★ [   360토큰, 2자식] After generating summary from a particular model, our aim is to compute summaries through
```
(이하 생략)
정답 절: [1] Medical guidelines’ condition-action statemen…(1706.042) / [2] We use three medical guidelines documents to…(1706.042) / [3] Hypertension, asthma, and rhinosinusitis guid…(1706.042) / [4] For the purposes of the CAp 2017 challenge we…(1707.075) / [5] Overall, the results of 8 systems were submit…(1707.075) / [6] Table TABREF22 presents the ranking of the sy…(1707.075) / [7] After generating summary from a particular mo…(1805.045) / [8] We here use machine learning based approach t…(1805.045) / [9] As we discussed earlier, summarization models…(1805.045)

### T5

```
★ [  7728토큰, 2자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
  ★ [  7707토큰, 2자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
    ★ [   750토큰, 2자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
      ★ [   735토큰, 2자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
        ★ [     5토큰, 잎] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
          [   730토큰, 2자식] Echoing Footsteps Awonderful corner for echoes, it has been remarked, that corner where th
            [   603토큰, 2자식] Echoing Footsteps Awonderful corner for echoes, it has been remarked, that corner where th
              [   582토큰, 2자식] Echoing Footsteps Awonderful corner for echoes, it has been remarked, that corner where th
                [    25토큰, 잎] Echoing Footsteps Awonderful corner for echoes, it has been remarked, that corner where th
                [   557토큰, 2자식] Ever busily winding the golden thread which bound her husband, and her father, and herself
                  [   441토큰, 2자식] Ever busily winding the golden thread which bound her husband, and her father, and herself
                    [   400토큰, 2자식] Ever busily winding the golden thread which bound her husband, and her father, and herself
                      [    57토큰, 잎] Ever busily winding the golden thread which bound her husband, and her father, and herself
                      [   343토큰, 2자식] At first, there were times, though she was a perfectly happy young wife, when her work wou
                        [   214토큰, 2자식] At first, there were times, though she was a perfectly happy young wife, when her work wou
                        [   129토큰, 잎] They came, and the shady house was sunny with a child’s laugh, and the Divine friend of ch
                    [    41토큰, 잎] Lo, Miss Pross, in harness of string, awakening the echoes, as an unruly charger, whip-cor
                  [   116토큰, 잎] Even when there were sounds of sorrow among the rest, they were not harsh nor cruel. Even
              [    21토큰, 잎] Suffer them and forbid them not. They see my Father’s face. O Father, blessed words! Thus,
            [   127토큰, 잎] Thus, the rustling of an Angel’s wings got blended with the other echoes, and they were no
        [    15토큰, 잎] The Echoes rarely answered to the actual tread of Sydney Carton. Some half-dozen times a y
      [  6957토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
        [  6923토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
          [  6905토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
            [  3947토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
              [   900토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
                [   202토큰, 2자식] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
                [   698토큰, 2자식] Mr. Stryver shouldered his way through the law, like some great engine forcing itself thro
                  [   464토큰, 2자식] Mr. Stryver shouldered his way through the law, like some great engine forcing itself thro
                    [    70토큰, 잎] Mr. Stryver shouldered his way through the law, like some great engine forcing itself thro
                    [   394토큰, 2자식] But, easy and strong custom, unhappily so much easier and stronger in him than any stimula
                      [    69토큰, 잎] But, easy and strong custom, unhappily so much easier and stronger in him than any stimula
                      [   325토큰, 2자식] Stryver was rich; had married a florid widow with property and three boys, who had nothing
                        [   113토큰, 잎] Stryver was rich; had married a florid widow with property and three boys, who had nothing
                        [   212토큰, 2자식] The polite rejection of the three lumps of bread-and-cheese had quite bloated Mr. Stryver
                  [   234토큰, 2자식] These were among the echoes to which Lucie, sometimes pensive, sometimes amused and laughi
            ★ [  3047토큰, 2자식] CHAPTER III “He is well, quite well!” Zossimov cried cheerfully as they entered. He had co
              ★ [     3토큰, 잎] CHAPTER III “He is well, quite well!” Zossimov cried cheerfully as they entered. He had co
                [  3044토큰, 2자식] “He is well, quite well!” Zossimov cried cheerfully as they entered. He had come in ten mi
                  [  2361토큰, 2자식] “He is well, quite well!” Zossimov cried cheerfully as they entered. He had come in ten mi
```
(이하 생략)
정답 절: [1] CHAPTER XXI. Echoing Footsteps Awonderful cor…(guten12) / [2] CHAPTER III “He is well, quite well!” Zossimo…(guten16) / [3] CHAPTER II. Mrs. John Dashwood now installed…(guten44) / [4] CHAPTER XI. THE GALLEY "L'HEUREUSE." The arch…(guten52) / [5] CHAPTER 1 Beside the rear window of the black…(guten96)