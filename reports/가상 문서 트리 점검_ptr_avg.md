# 가상 문서 트리·검색 점검 (2026-11-24, 최종안 그대로)

가상 문서 = 실제 Qasper 논문 절·소설 장을 이어 붙인 글(정답 경계·계층을 앎). 최종안: 문장 단위 + 라운드 트리 + 잎 200 + 같은 비중 경로 점수 + 칸 평균 우선순위.
- **절과 거의 같은 칸**: 정답 절과 겹침 비율(Jaccard) ≥ 0.9인 칸이 트리 어딘가에 있음. **정확히 같은 칸**: ≥ 0.98.
- **경계 = 칸 시작**: 정답 경계에서 시작하는 칸(어느 단계든)이 있음. **경계가 잎 안**: 경계를 가운데 품은 잎(두 절이 섞인 잎)이 있음.

## 1. 트리: 정답 구조를 되찾나

| 시험 | 정답 절 수 | 절과 거의 같은 칸(≥0.9) | 정확히 같은 칸(≥0.98) | 절 겹침 평균 | 경계 = 칸 시작 | 경계가 잎 안(섞임) | 윗단계 묶음(논문) ≥0.9 |
|---|---|---|---|---|---|---|---|
| T1 서로 다른 논문 6절 | 180 | 61% | 51% | 0.87 | 73% | 27% | – |
| T2 논문 3편 × 3절 | 270 | 40% | 24% | 0.79 | 61% | 39% | 54% (평균 0.85) |
| T3 짧은 절 포함 | 180 | 61% | 47% | 0.86 | 70% | 30% | – |
| T4 제목 삭제(T1) | 180 | 54% | 47% | 0.85 | 80% | 20% | – |
| T4 제목 삭제(T2) | 270 | 30% | 22% | 0.74 | 62% | 38% | 53% (평균 0.83) |
| T5 소설 5장 | 50 | 56% | 34% | 0.80 | 60% | 40% | – |

- T3 짧은 절(1~2문장)이 따로 칸으로 남은 비율(≥0.9): **77%**, 겹침 평균 0.88

## 2. 검색: 원래 질문으로 정답 절을 찾나

| 시험 | 예산 | 질문 수 | 근거 회수 | 예산 중 정답 절 | 예산 중 정답 논문 | 담은 칸 수 |
|---|---|---|---|---|---|---|
| T1 | 1024 | 16 | 82.3 | 32% | 32% | 5.6 |
| T1 | 2048 | 16 | 94.8 | 19% | 19% | 3.3 |
| T2 | 1024 | 28 | 76.8 | 25% | 60% | 5.2 |
| T2 | 2048 | 28 | 92.9 | 15% | 38% | 4.7 |

## 3. 예시 트리(각 시험 첫 문서). ★ = 정답 절 시작에서 시작하는 칸, [정답 절 번호]


### T1

```
★ [  1919토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
  ★ [   635토큰, 2자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
    ★ [   411토큰, 3자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
      ★ [   174토큰, 7자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
        [   146토큰, 잎] The values obtained for the Zipf exponent are in line with the theoretical bounds 1.6-2.4
        [    91토큰, 잎] The Zipf exponent measured in the overall corpus is also much lower than the INLINEFORM0 f
    ★ [   224토큰, 3자식] Classical Machine Learning Models Every classical model was considered on the condition it
    [  1284토큰, 4자식] The importance of the recovery concept in the design of mental health services has recentl
      [   246토큰, 3자식] The importance of the recovery concept in the design of mental health services has recentl
    ★ [   402토큰, 4자식] Conclusion In this paper we investigate whether linguistic input features are beneficial t
      ★ [    64토큰, 잎] Conclusion In this paper we investigate whether linguistic input features are beneficial t
        [   111토큰, 잎] We empirically test the inclusion of various linguistic features, including lemmas, part-o
        [   133토큰, 잎] In the future, we expect several developments that will shed more light on the usefulness
      ★ [    94토큰, 잎] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
      [   281토큰, 3자식] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
        [   105토큰, 잎] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
        [   102토큰, 잎] Models G-1,2,3 used projected LSTM (LSTMP) BIBREF24 with 40 dimension MFCCs and 50 dimensi
        [    74토큰, 잎] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
      [   355토큰, 3자식] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
        [   160토큰, 잎] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
        [   104토큰, 잎] We use a standard 1-layer BiLSTM partitioned into two subspaces, a shared subspace and a p
        [    91토큰, 잎] We initialize the cross-stitch unit to imbalanced, set the standard deviation of the Gauss
```
정답 절: [1] Zipf's law on Twitter Figure FIGREF15 shows t…(1903.043) / [2] Classical Machine Learning Models Every class…(2003.074) / [3] Impact and conclusion The importance of the r…(1906.010) / [4] Conclusion In this paper we investigate wheth…(1606.028) / [5] DNN, BLSTM and TDNN-LSTM The deep learning mo…(1804.053) / [6] Models We compare both traditional baselines…(1908.110)

### T2

```
★ [  2841토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
  ★ [  1239토큰, 4자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
    ★ [   277토큰, 2자식] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
      ★ [    91토큰, 잎] Condition-Action Extraction Medical guidelines’ condition-action statements provide inform
        [   186토큰, 2자식] Given an input statement, classify it to one of the three categories: NC (no condition) if
      [   288토큰, 2자식] In this work we focus only on statements that follow the above sentence categorization rul
        [   155토큰, 잎] In this work we focus only on statements that follow the above sentence categorization rul
      ★ [   133토큰, 잎] Gold Standard Datasets We use three medical guidelines documents to create gold standard d
      [   372토큰, 2자식] Using regular expressions, as described above, we selected candidate sentences from text f
        [   291토큰, 3자식] Using regular expressions, as described above, we selected candidate sentences from text f
          [    89토큰, 잎] Using regular expressions, as described above, we selected candidate sentences from text f
          [   136토큰, 잎] The annotation of the guidelines text (the next step), focused on determining whether ther
          [    66토큰, 잎] The paraphrased sentence conveys same meaning. So it became a condition-consequence senten
        [    81토큰, 잎] We also annotated the type of sentences based on their semantics: We classified them into
    ★ [   302토큰, 2자식] Model Performance Hypertension, asthma, and rhinosinusitis guidelines and gold standard da
      ★ [   122토큰, 잎] Model Performance Hypertension, asthma, and rhinosinusitis guidelines and gold standard da
        [   180토큰, 3자식] We used Weka BIBREF10 classifiers to create our models. ZeroR, Naïve Bayes, J48, and rando
    [  1602토큰, 3자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
      [   435토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
        [   148토큰, 잎] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
        [   287토큰, 3자식] To collect the tweets that were used to construct the dataset we relied on the Twitter str
          [    93토큰, 잎] To collect the tweets that were used to construct the dataset we relied on the Twitter str
          [    74토큰, 잎] In total, we collected 10,000 unique tweets from September 1st until September the 15th of
          [   120토큰, 잎] The latter subset is biased towards information in the interest of the corporation such as
    ★ [   662토큰, 3자식] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
      ★ [   415토큰, 4자식] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
        ★ [    79토큰, 잎] Description of the Systems Overall, the results of 8 systems were submitted for evaluation
          [    96토큰, 잎] Submission 1 BIBREF2 The system relies on a recurrent neural network (RNN). More precisely
          [   155토큰, 잎] The authors develop a set of features divided into six families (orthographic, morphosynta
          [    85토큰, 잎] Submission 5 BIBREF6 The authors propose a bidirectional LSTM neural network architecture
        [   129토큰, 잎] Specifically, the system is based on CRF and relies on features provided by context, POS t
        [   118토큰, 잎] Table TABREF22 presents the ranking of the systems with respect to their F1-score as well
    ★ [   505토큰, 2자식] Single Document Summarization After generating summary from a particular model, our aim is
      ★ [   209토큰, 3자식] Single Document Summarization After generating summary from a particular model, our aim is
        [   296토큰, 5자식] BIBREF23 as factor. INLINEFORM2 We proceed in the following manner:- For each document in
          [    19토큰, 잎] BIBREF23 as factor. INLINEFORM2 We proceed in the following manner:- For each document in
          [    57토큰, 잎] For each document in training set generate summary using each model independently, compute
          [    48토큰, 잎] We now obtain cWeight as we did previously, and formulate cumulative summary, capturing th
        ★ [    52토큰, 잎] Domain-Specific Single Document Summarization As we discussed earlier, summarization model
          [   120토큰, 잎] For each set of documents we train on, we generate document vector using bidirectional GRU
```
(이하 생략)
정답 절: [1] Condition-Action Extraction Medical guideline…(1706.042) / [2] Gold Standard Datasets We use three medical g…(1706.042) / [3] Model Performance Hypertension, asthma, and r…(1706.042) / [4] The Released Dataset For the purposes of the…(1707.075) / [5] Description of the Systems Overall, the resul…(1707.075) / [6] Results Table TABREF22 presents the ranking o…(1707.075) / [7] Single Document Summarization After generatin…(1805.045) / [8] Multi-Document/Domain-Specific Summarization…(1805.045) / [9] Domain-Specific Single Document Summarization…(1805.045)

### T3

```
★ [  1746토큰, 5자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
  ★ [   411토큰, 3자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
    ★ [   174토큰, 7자식] Zipf's law on Twitter Figure FIGREF15 shows the distribution of word counts in the overall
      [   146토큰, 잎] The values obtained for the Zipf exponent are in line with the theoretical bounds 1.6-2.4
      [    91토큰, 잎] The Zipf exponent measured in the overall corpus is also much lower than the INLINEFORM0 f
  ★ [   224토큰, 3자식] Classical Machine Learning Models Every classical model was considered on the condition it
    [   475토큰, 5자식] The importance of the recovery concept in the design of mental health services has recentl
      [    73토큰, 잎] The importance of the recovery concept in the design of mental health services has recentl
    ★ [    64토큰, 잎] Conclusion In this paper we investigate whether linguistic input features are beneficial t
      [   111토큰, 잎] We empirically test the inclusion of various linguistic features, including lemmas, part-o
      [   133토큰, 잎] In the future, we expect several developments that will shed more light on the usefulness
    ★ [    94토큰, 잎] DNN, BLSTM and TDNN-LSTM The deep learning models (Models F,G,H) are based on alignment e,
    [   281토큰, 3자식] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
      [   105토큰, 잎] Data augmentation with speed perturbation BIBREF23 was implemented in Models G, H to incre
      [   102토큰, 잎] Models G-1,2,3 used projected LSTM (LSTMP) BIBREF24 with 40 dimension MFCCs and 50 dimensi
      [    74토큰, 잎] We compare both traditional baselines using bag-of-words (BOW) as features on Logistic reg
    [   355토큰, 3자식] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
      [   160토큰, 잎] We chose to use Sluice networks BIBREF8 since they are suitable for loosely related tasks
      [   104토큰, 잎] We use a standard 1-layer BiLSTM partitioned into two subspaces, a shared subspace and a p
      [    91토큰, 잎] We initialize the cross-stitch unit to imbalanced, set the standard deviation of the Gauss
```
정답 절: [1] Zipf's law on Twitter Figure FIGREF15 shows t…(1903.043) / [2] Classical Machine Learning Models Every class…(2003.074) / [3] Impact and conclusion The importance of the r…(1906.010) / [4] Conclusion In this paper we investigate wheth…(1606.028) / [5] DNN, BLSTM and TDNN-LSTM The deep learning mo…(1804.053) / [6] Models We compare both traditional baselines…(1908.110)

### T4-T2

```
★ [  2791토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
  ★ [  1226토큰, 3자식] Medical guidelines’ condition-action statements provide information to determine "what to
    ★ [   272토큰, 2자식] Medical guidelines’ condition-action statements provide information to determine "what to
      ★ [    86토큰, 잎] Medical guidelines’ condition-action statements provide information to determine "what to
        [   186토큰, 2자식] Given an input statement, classify it to one of the three categories: NC (no condition) if
      [   283토큰, 2자식] In this work we focus only on statements that follow the above sentence categorization rul
        [   155토큰, 잎] In this work we focus only on statements that follow the above sentence categorization rul
      ★ [   128토큰, 잎] We use three medical guidelines documents to create gold standard datasets. They provide s
      [   671토큰, 3자식] Using regular expressions, as described above, we selected candidate sentences from text f
        [   291토큰, 3자식] Using regular expressions, as described above, we selected candidate sentences from text f
          [    89토큰, 잎] Using regular expressions, as described above, we selected candidate sentences from text f
          [   136토큰, 잎] The annotation of the guidelines text (the next step), focused on determining whether ther
          [    66토큰, 잎] The paraphrased sentence conveys same meaning. So it became a condition-consequence senten
        [   200토큰, 3자식] We also annotated the type of sentences based on their semantics: We classified them into
        [   180토큰, 3자식] We used Weka BIBREF10 classifiers to create our models. ZeroR, Naïve Bayes, J48, and rando
    [  1565토큰, 3자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
      [   431토큰, 2자식] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
        [   144토큰, 잎] In ongoing work we hope to reduce or close this gap by adding semantic and discourse infor
        [   287토큰, 3자식] To collect the tweets that were used to construct the dataset we relied on the Twitter str
          [    93토큰, 잎] To collect the tweets that were used to construct the dataset we relied on the Twitter str
          [    74토큰, 잎] In total, we collected 10,000 unique tweets from September 1st until September the 15th of
          [   120토큰, 잎] The latter subset is biased towards information in the interest of the corporation such as
    ★ [   655토큰, 3자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
      ★ [   410토큰, 4자식] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
        ★ [    74토큰, 잎] Overall, the results of 8 systems were submitted for evaluation. Among them, 7 submitted a
          [    96토큰, 잎] Submission 1 BIBREF2 The system relies on a recurrent neural network (RNN). More precisely
          [   155토큰, 잎] The authors develop a set of features divided into six families (orthographic, morphosynta
          [    85토큰, 잎] Submission 5 BIBREF6 The authors propose a bidirectional LSTM neural network architecture
        [   127토큰, 잎] Specifically, the system is based on CRF and relies on features provided by context, POS t
      ★ [   118토큰, 잎] Table TABREF22 presents the ranking of the systems with respect to their F1-score as well
    ★ [   479토큰, 2자식] After generating summary from a particular model, our aim is to compute summaries through
      ★ [   192토큰, 3자식] After generating summary from a particular model, our aim is to compute summaries through
        [   287토큰, 4자식] BIBREF23 as factor. INLINEFORM2 We proceed in the following manner:- For each document in
          [    19토큰, 잎] BIBREF23 as factor. INLINEFORM2 We proceed in the following manner:- For each document in
          [    57토큰, 잎] For each document in training set generate summary using each model independently, compute
          [    91토큰, 잎] We now obtain cWeight as we did previously, and formulate cumulative summary, capturing th
          [   120토큰, 잎] For each set of documents we train on, we generate document vector using bidirectional GRU
```
정답 절: [1] Medical guidelines’ condition-action statemen…(1706.042) / [2] We use three medical guidelines documents to…(1706.042) / [3] Hypertension, asthma, and rhinosinusitis guid…(1706.042) / [4] For the purposes of the CAp 2017 challenge we…(1707.075) / [5] Overall, the results of 8 systems were submit…(1707.075) / [6] Table TABREF22 presents the ranking of the sy…(1707.075) / [7] After generating summary from a particular mo…(1805.045) / [8] We here use machine learning based approach t…(1805.045) / [9] As we discussed earlier, summarization models…(1805.045)

### T5

```
★ [  7725토큰, 4자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
  ★ [  3203토큰, 4자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
    ★ [  1652토큰, 5자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
      ★ [   471토큰, 4자식] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
        ★ [    29토큰, 잎] CHAPTER XXI. Echoing Footsteps Awonderful corner for echoes, it has been remarked, that co
          [   210토큰, 5자식] Ever busily winding the golden thread which bound her husband, and her father, and herself
          [   122토큰, 잎] That time passed, and her little Lucie lay on her bosom. Then, among the advancing echoes,
          [   110토큰, 잎] Ever busily winding the golden thread that bound them all together, weaving the service of
        [   279토큰, 3자식] Even when there were sounds of sorrow among the rest, they were not harsh nor cruel. Even
          [   124토큰, 잎] Even when there were sounds of sorrow among the rest, they were not harsh nor cruel. Even
          [    13토큰, 잎] They see my Father’s face. O Father, blessed words! Thus, the rustling of an Angel’s wings
          [   142토큰, 잎] Thus, the rustling of an Angel’s wings got blended with the other echoes, and they were no
        [   150토큰, 잎] Some half-dozen times a year, at most, he claimed his privilege of coming in uninvited, an
        [    52토큰, 잎] Carton was the first stranger to whom little Lucie held out her chubby arms, and he kept h
        [   700토큰, 4자식] Mr. Stryver shouldered his way through the law, like some great engine forcing itself thro
          [    70토큰, 잎] Mr. Stryver shouldered his way through the law, like some great engine forcing itself thro
          [   161토큰, 잎] But, easy and strong custom, unhappily so much easier and stronger in him than any stimula
          [   234토큰, 4자식] here are three lumps of bread-and-cheese towards your matrimonial picnic, Darnay!” The pol
          [   235토큰, 4자식] These were among the echoes to which Lucie, sometimes pensive, sometimes amused and laughi
    ★ [   784토큰, 4자식] CHAPTER III “He is well, quite well!” Zossimov cried cheerfully as they entered. He had co
      ★ [    95토큰, 잎] CHAPTER III “He is well, quite well!” Zossimov cried cheerfully as they entered. He had co
        [   408토큰, 4자식] Raskolnikov really was almost well, as compared with his condition the day before, but he
          [   118토큰, 잎] Raskolnikov really was almost well, as compared with his condition the day before, but he
          [   109토큰, 잎] The pale, sombre face lighted up for a moment when his mother and sister entered, but this
          [    66토큰, 잎] He saw later that almost every word of the following conversation seemed to touch on some
          [   115토큰, 잎] “Yes, I see myself now that I am almost well,” said Raskolnikov, giving his mother and sis
        [   120토큰, 잎] “In another three or four days, if he goes on like this, he will be just as before, that i
        [   161토큰, 잎] Now that one can talk to you, I should like to impress upon you that it is essential to av
      [   298토큰, 2자식] Zossimov, who had begun his sage advice partly to make an effect before the ladies, was ce
        [   136토큰, 잎] Zossimov, who had begun his sage advice partly to make an effect before the ladies, was ce
        [   162토큰, 잎] “I don’t know how to thank him either,” Raskolnikov went on, suddenly frowning and looking
      [   469토큰, 2자식] “I say nothing about him,” added Raskolnikov, pointing to Razumihin, “though he has had no
        [   259토큰, 5자식] “I say nothing about him,” added Raskolnikov, pointing to Razumihin, “though he has had no
          [    60토큰, 잎] “I say nothing about him,” added Raskolnikov, pointing to Razumihin, “though he has had no
          [    48토큰, 잎] If he had had more penetration he would have seen that there was no trace of sentimentalit
          [    57토큰, 잎] “As for you, mother, I don’t dare to speak,” he went on, as though repeating a lesson lear
          [    37토큰, 잎] When he had said this, he suddenly held out his hand to his sister, smiling without a word
          [    57토큰, 잎] Dounia caught it at once, and warmly pressed his hand, overjoyed and thankful. It was the
        [   210토큰, 2자식] “Yes, that is what I love him for,” Razumihin, exaggerating it all, muttered to himself, w
    [  1502토큰, 2자식] Mrs. John Dashwood now installed herself mistress of Norland; and her mother and sisters-i
```
(이하 생략)
정답 절: [1] CHAPTER XXI. Echoing Footsteps Awonderful cor…(guten12) / [2] CHAPTER III “He is well, quite well!” Zossimo…(guten16) / [3] CHAPTER II. Mrs. John Dashwood now installed…(guten44) / [4] CHAPTER XI. THE GALLEY "L'HEUREUSE." The arch…(guten52) / [5] CHAPTER 1 Beside the rear window of the black…(guten96)