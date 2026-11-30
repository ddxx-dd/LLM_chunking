# 제목 복원이 내용 트리보다 먼저다

**결론 먼저:** HiChunk 수준의 트리를 LLM 없이 만들려면, 잘 만든 내용 군집보다 **"빠졌거나 숨은 제목을 정밀하게 되살리고, 제목이 없는 구간에만 얕은 다분기 트리를 덧붙이는 것"**이 핵심입니다. 이유는 세 가지입니다. 첫째, HiChunk는 사실상 "Markdown 제목을 지운 문서에서 제목 위치와 깊이를 되살리는" 지도학습 모델입니다. 학습 정답이 100% 제목에서 나옵니다([GitHub build_train_data.py](https://github.com/TencentCloudADP/hichunk/blob/main/build_train_data.py)). 둘째, 계층 이득은 3단계에서 멈춥니다([ACL 2026](https://aclanthology.org/2026.acl-long.1372.pdf)). 셋째, 제목 검출은 텍스트만 보는 작은 분류기로도 F1 94~97이 나옵니다([HRDoc](https://arxiv.org/pdf/2303.13839v1.pdf)). 우리 수치도 같은 방향을 가리킵니다. 제목이 있으면 81.6으로 HiChunk+AM 재현값 80.5와 동률이고, 내용만으로 만든 트리는 약 75입니다. 따라서 약 6점의 격차는 군집 알고리즘이 아니라 **구조 신호의 품질**에서 생깁니다. 지금 규칙은 HiCBench에서 재현율이 69%로 충분하지만 정밀도가 30%에 그칩니다. 그래서 다음 한 수는 "후보는 넓게 뽑고, 형식 + 내용 경계 + 약지도 분류기로 거르기"입니다. 독창성은 LLM 없는 트리 자체(SproutRAG·SCT가 이미 있음)가 아니라 **제목 사전 정보와 임베딩 분할을 한 트리로 묶은 결합**, 그리고 **HiChunk 공식 틀에서 정면 비교**한다는 점에 걸어야 합니다.

표기: **[추론]** = 원문 인용이 아닌 판단, **[우리]** = 우리 실험 결과.

## HiChunk는 사실상 "지운 제목 복원기"이고, 3단계에서 이득이 멈춘다

HiChunk는 문서를 문장으로 나누고, 각 문장을 `"{줄 번호} @ {문장}"` 꼴로 100자까지 잘라 넣습니다. 그러면 LLM이 `"{줄 번호}, {Level N}, {제목 여부}"` 목록을 생성합니다. 16K 창을 넘는 문서는 슬라이딩 창으로 처리하고, 이때 생기는 "hierarchical drift"는 이미 예측한 구조를 압축한 잔여 줄로 막습니다([ACL 2026](https://aclanthology.org/2026.acl-long.1372.pdf)). 학습은 **Qwen3-4B 전체 파라미터 SFT**입니다(lr 1e-5, 배치 64, 2 epoch). 데이터는 Gov-report·Qasper·Wiki-727K이고, 정답은 `#`의 개수(=레벨)와 제목 줄 위치(=경계)입니다. 증강으로는 1단계 절을 섞거나 절을 잘라 냅니다([GitHub](https://github.com/TencentCloudADP/hichunk/blob/main/build_train_data.py)). 미세조정은 필수입니다. 같은 모델을 few-shot으로 쓰면 HiCBench F1_ALL이 0.22~0.23으로, 미세조정한 0.545에 크게 못 미칩니다([ACL 2026 §5.10](https://aclanthology.org/2026.acl-long.1372.pdf)). 한편 도메인이 바뀌면 크게 떨어집니다. F1_L1은 학습 도메인인 Gov-report에서 0.95, Qasper에서 0.67이지만, HiCBench에서는 **0.48**입니다([arXiv v3](https://arxiv.org/html/2509.11552v3)). 즉 사람이 주석한 HiCBench 경계를 HiChunk도 절반밖에 맞히지 못하는데, 그래도 RAG 점수는 가장 높습니다. 이 점은 "경계를 정확히 맞히는 것"보다 "쓸 만한 다단계 트리 + 크기 통제 + 예산 병합"이 점수를 만든다는 해석을 뒷받침합니다 [추론].

RAG 쪽 이득은 근거가 조밀한 데이터에 몰려 있습니다. Qwen3-32B 기준 HiCBench T1 ERec은 FC200 74.06 → HC200 77.68 → HC200+AM **81.03**입니다. 반면 LongBench에서는 차이가 1점 안쪽이고, 평균으로 보면 LumberChunker가 여전히 강합니다([arXiv v3](https://arxiv.org/html/2509.11552v3)). 설계 원칙으로 옮길 수 있는 사실이 셋 있습니다. 첫째, Auto-Merge는 **평평한 청크 위에서는 거의 효과가 없습니다**(SC+AM +0.60, LC+AM +0.46, HC+AM +2.67). 둘째, L1만 쓰면 부모가 너무 거칠어 AM이 오히려 해가 됩니다. 셋째, 최대 레벨을 1→3으로 늘리면 오르고, 그 뒤로는 거의 변하지 않습니다([ACL 2026](https://aclanthology.org/2026.acl-long.1372.pdf)). 저자들이 적은 한계는 깊은 계층의 **데이터 부족**과, 위층 정확도가 아래층 예측에 묶이는 **funnel effect**입니다. 향후 과제로는 "How to model high-level structures more efficiently"를 듭니다([ACL 2026 §7](https://aclanthology.org/2026.acl-long.1372.pdf)). 적지 않은 약점도 있습니다. 색인할 때 GPU LLM이 필요하고(Qasper 1.5 s/doc, GutenQA 60 s/doc), 유의성 검정이 없습니다. 또 공개 체크포인트는 Qwen3가 아니라 Youtu-LLM 구조입니다([HF](https://huggingface.co/tencent/Youtu-HiChunk)).

## 2024-2026 흐름은 "싼 트리 + 잎에서 시작하는 검색"으로 모인다

트리를 만드는 방식은 크게 넷으로 갈립니다. LLM 요약(RAPTOR), 미세조정 LLM(HiChunk), 제목 트리 + LLM 라우터(RDR2 Findings EMNLP 2025, RIT-RAG 2026), 그리고 LLM 없는 학습 트리(SproutRAG 2026)입니다. RDR2는 제목 트리를 쓰지만 질의 시점에 LLM 라우터가 트리를 펼칩니다([Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1339.pdf)). RIT-RAG는 스스로 "weak headings or poor parsing can limit the quality of the map"이라고 적었습니다([arXiv 2610.11370](https://arxiv.org/abs/2610.11370)). 제목 트리 방식의 약점이 바로 우리가 메우려는 지점입니다. SproutRAG는 문장을 학습된 어텐션으로 상향 이진 병합하고 "without additional LLM calls"를 내세웁니다. 그러나 스스로 "binary tree, which may be restrictive"와 "requires an upfront training stage"를 한계로 적었습니다([SproutRAG](https://arxiv.org/html/2606.18381)).

검색 방향에 대한 근거는 상향식을 지지합니다. Semantic Compression Trees는 LLM 없는 트리에서 **루트부터 내려가는 탐색이 실패**했다고 보고합니다(문서 선택 20.2% vs 평탄 검색 39.3%)([arXiv 2608.21610](https://arxiv.org/abs/2608.21610)). RAPTOR도 트리 순회보다 모든 층을 한 순위에 섞는 collapsed tree가 낫다고 보고했습니다([RAPTOR](https://arxiv.org/html/2401.18059)). 비용에 대한 회의도 뚜렷합니다. Vectara 연구는 의미 청킹의 비용이 "not justified by consistent performance gains"라고 결론지었고([arXiv 2410.13070](https://arxiv.org/abs/2410.13070)), StrucChunk는 "section-boundary alignment is the dominant factor"라고 보고했습니다([arXiv 2610.26313](https://arxiv.org/abs/2610.26313)). 정리하면 흐름은 **구조 경계가 가장 중요하고, LLM은 비싸며, 검색은 잎에서 시작한다**로 모입니다. 우리 방향은 이 흐름 한가운데에 있지만, 그만큼 붐비는 자리이기도 합니다.

## LLM 없는 선행연구: 평평한 경계는 많고, 계층과 레벨은 비어 있다

지도 분할기는 Wikipedia 목차를 정답으로 씁니다. Wiki-727K Pk는 22.13(Koshorek 2018)에서 13.89(Yu 외, EMNLP 2023)까지 내려왔고, Longformer급 인코더는 V100에서 초당 약 1.6만 토큰을 처리합니다([arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)). 그런데 Koshorek 데이터는 계층을 모두 보존하는데도 모델은 "only predict the top-level segmentation"합니다([ar5iv 1803.09337](https://ar5iv.labs.arxiv.org/html/1803.09337)). 그 뒤 계열도 모두 평평한 경계만 냅니다. 도메인 밖에서는 Pk가 25~31로 나빠집니다. 비지도 쪽 최선은 Embed-KCPD입니다. 문장 임베딩 + 벌점 변화점 탐지를 PELT로 선형 시간에 풀고, Wiki-50 Pk 38~47을 냅니다. 이는 지도 모델의 16~18과 큰 차이가 있습니다([arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)). 진짜 트리를 내는 LLM 없는 방법은 드뭅니다. TreeSeg는 임베딩 하향 이진 분할로 트리를 만들지만 **정답 개수 K를 받고 평가**하며, 깊어질수록 Pk가 0.28에서 0.39로 나빠집니다([arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)). Ward 목적함수 자체도 새롭지 않습니다. 선형 커널 KCPD가 곧 구간 SSE 최소화이고, 인접 제약 Ward HAC는 adjclust에 있습니다([adjclust](https://arxiv.org/abs/1902.01596)).

제목 복원 연구에서는 **"제목인가"는 쉽고 "몇 레벨인가"는 어렵다**는 결론이 일관됩니다. HRDoc에서 줄 텍스트만 쓰는 Sentence-BERT의 Section F1은 97.30(Simple), 94.26(Hard)입니다. 시각 정보만 쓰면 37 안팎에 그칩니다([HRDoc](https://arxiv.org/pdf/2303.13839v1.pdf)). 반면 여러 종류가 섞인 DocHieNet에서는 관계 F1이 텍스트 전용 XLM-R 69.1, 레이아웃 모델 77.8이고, **규칙 기반 DocParser는 23.3 / TEDS 6.8**로 무너집니다([DocHieNet](https://aclanthology.org/2024.emnlp-main.65.pdf)). Docling은 레벨 신호를 PDF outline → 번호 체계 → 글자 크기 순위 순으로 씁니다. 그리고 "a wrong level is worse than a missing one"이라는 이유로 레벨 추론을 기본으로 꺼 둡니다([Docling](https://docling-project.github.io/docling/usage/heading_levels/)). 아직 비어 있는 곳은 둘입니다. 하나는 **제목을 지운 텍스트에서 경계와 레벨을 함께 예측하는 비생성형 모델**이고, 다른 하나는 **분할 지표와 RAG 검색 지표의 관계를 재는 연구**입니다. 후자에 대한 간접 증거로, Koshorek 분할기를 재학습해 Pk가 35로 원래보다 나빠졌는데도 RAG에서는 고정 크기 대비 1.6~2.6점 이득이 남았다는 결과가 있습니다([arXiv 2507.09935](https://arxiv.org/html/2507.09935)).

## 우리 수치가 말하는 것: 병목은 정밀도와 트리 모양이다

**[우리]** 결과를 위 근거와 맞춰 읽으면 진단은 셋입니다. 첫째, 제목이 있는 트리(81.6)가 HiChunk(80.5)와 동률이라는 것은 HiChunk가 배운 것과 우리가 쓰는 것이 같은 정보, 곧 제목이라는 뜻입니다. 따라서 LLM 없이 같은 수준에 가는 길은 **제목을 되살리는 것**입니다 [추론]. 둘째, 이진 트리에서 올라가기 이득이 작은 것은 예상할 수 있는 결과입니다. HiChunk 이득이 3단계에서 멈추고, AM이 평평한 출력이나 너무 거친 부모 위에서 효과가 없으며, SproutRAG도 이진 트리를 한계로 꼽기 때문입니다. 이진 트리는 부모마다 자식이 2개뿐이라 한 번 올라갈 때 얻는 문맥이 작습니다. 게다가 층이 깊어 의미 있는 크기의 부모까지 가려면 여러 번 올라가야 하고, 그 과정의 매 단계가 잡음 판정입니다 [추론]. 셋째, 규칙의 정밀도가 HiCBench 30%, Qasper 81%인 것은 DocParser가 DocHieNet에서 무너진 것과 같은 현상입니다. 형식이 균일한 논문에서는 규칙이 통하지만, 섞인 문서에서는 짧은 줄·번호 목록·표 머리글이 제목처럼 보입니다. 재현율은 이미 69%로 쓸 만하므로, **고칠 곳은 후보 생성이 아니라 필터**입니다.

## 트리 구축 설계 제안: 넓게 뽑고, 둘로 확인하고, 얕게 쌓는다

아래 설계는 위 근거에서 끌어낸 **[추론]**입니다. 각 단계에 근거를 함께 적었습니다.

| 단계 | 하는 일 | 근거 |
|---|---|---|
| 1. 후보 | 지금 규칙(번호·짧은 줄·대문자 등)으로 제목 후보를 넓게 뽑음(재현율 우선) | 우리 재현율 69/99%. HiPS: 규칙만으로는 "no reliable pattern" |
| 2. 필터 A: 형식 분류기 | 줄 텍스트 + 형식 특징 + 문장 임베딩을 넣는 작은 분류기(로지스틱/MLP/소형 인코더). 정답은 **원격 지도**: Qasper·GovReport·docx 스타일(Heading n)에서 제목을 지운 평문 | HRDoc SBERT Section F1 94~97. HiChunk와 같은 정답 생성 방식을 인코더로 대체 |
| 3. 필터 B: 내용 경계 확인 | 후보 위치에서 임베딩 변화점 비용(구간 SSE 감소)이 유의할 때만 제목으로 받아들임. 형식과 내용이 **둘 다** 경계라고 할 때만 승격하고, 한쪽만이면 Ward 후보 경계로 강등 | Embed-KCPD(같은 SSE 목적), StrucChunk "boundary alignment dominant" |
| 4. 레벨 | 번호 깊이(1.2.3) → 문서 안 형식 클래스의 상대 순위 → 확신이 낮으면 **같은 레벨로 평평하게** | Docling 우선순위와 "wrong level worse than missing" |
| 5. 제목 없는 큰 절 | 인접 제약 Ward/KCPD로 경계를 구한 뒤, 덴드로그램을 이진 그대로 쓰지 않음. 병합 높이 간격이 큰 곳(여러 벌점 β에서 살아남는 경계)만 남겨 **최대 2~3층, 부모당 자식 3개 이상의 다분기 트리**로 압축 | HiChunk L3 포화, SproutRAG 이진 한계, TreeSeg 깊은 층 악화 |
| 6. 크기 통제 | 잎은 고정 크기(≈200토큰)로 재분할(HC200과 같은 방식). 부모 크기에는 상한(θ)을 둠 | HiChunk HC200 동기, L1 부모 과대 시 AM 손해 |
| 7. 검색 | 평탄 검색으로 잎 → 예산 안에서 올라가기(현행 규칙). **같은 트리에서 Auto-Merge 규칙과 비교하는 어블레이션** 필수 | SCT 하향 실패, RAPTOR collapsed 우세, HiChunk AM |

장기적으로 가장 유망한 확장은 2·3단계를 하나로 합치는 것입니다. 즉 **제목을 지운 문서에서 문장마다 "경계 여부 + 레벨"을 동시에 예측하는 인코더**를 원격 지도로 학습합니다. HiChunk의 학습 데이터와 증강(절 섞기, 절 자르기)을 그대로 쓰되, 생성형 4B LLM을 Longformer급 분류기로 바꾸는 구성입니다. 선행연구에서 비어 있는 칸이고, 비용도 HiChunk의 수십 분의 1 수준이 될 것입니다 [추론]. 다만 이것은 "학습 없음"이라는 주장을 포기하게 만듭니다. 또 지도 분할기가 도메인 밖에서 Pk 25~31로 떨어지는 문제와, HiChunk 자신도 HiCBench에서 F1_L1 0.48에 그친 점을 보면, HiCBench 같은 이질적 문서에서의 이득은 장담할 수 없습니다.

독창성 공백은 셋입니다. 첫째, 제목 사전 정보와 임베딩 분할을 한 트리로 묶은 학술 논문을 이번 조사 범위에서 찾지 못했습니다. 둘째, LLM 없는 계층을 HiCBench T1/T2·Qasper에서 같은 예산으로 HiChunk와 정면 비교한 연구도 찾지 못했습니다. 셋째, 제목 품질(제거·가짜 제목 주입)을 변인으로 삼아 구조 청커의 손해를 정량화한 벤치마크도 없습니다. OHRBench는 청킹을 1024토큰으로 고정했고([arXiv 2604.00500](https://arxiv.org/html/2604.00500)), StruNRAG는 제목 노이즈를 다루지 않습니다([ACL Findings 2026](https://aclanthology.org/2026.findings-acl.955.pdf)). 위험도 분명합니다. 올라가기 규칙은 HIRO의 부모-자식 Δ 규칙([HIRO](https://arxiv.org/html/2406.09979))이나 Auto-Merge의 변형으로 읽힐 수 있습니다. "LLM 없는 트리" 자체도 SproutRAG·SCT 때문에 새로움 주장으로는 약합니다. HiSem-RAG(MDPI 2026)는 전문을 확인하지 못했는데, 제목 트리에 군집을 결합한 방식이라면 핵심 주장과 겹칩니다. 마지막으로 필터가 HiCBench의 정밀도를 끌어올리지 못하면 75와 81.6 사이의 격차가 그대로 남아, "제목이 있을 때만 HiChunk급"이라는 약한 결론이 됩니다.

## 결론

이번 조사가 바꾼 관점은 이렇습니다. "더 좋은 내용 군집으로 트리를 만든다"는 목표는 HiChunk와 경쟁하는 올바른 축이 아닙니다. HiChunk 자체가 제목 복원 모델이기 때문입니다. 경쟁 축은 **같은 제목 정보를 얼마나 싸고 정밀하게 되살리느냐**이고, 내용 기반 분할은 제목이 끝내 없는 구간을 메우는 보조로 두는 것이 맞습니다. 실험 우선순위도 여기서 정해집니다. 첫째로 HiCBench에서 필터 A·B를 붙였을 때 정밀도 30%가 얼마나 오르고, 그 결과 ERec이 75에서 81.6 쪽으로 얼마나 이동하는지를 봅니다(제목 정밀도와 ERec의 용량-반응 곡선 자체가 새 기여입니다). 둘째로 이진 트리와 2~3층 다분기 트리를 같은 올라가기 규칙으로 비교합니다. 이 두 실험이 성공하면 "LLM 0회, 학습 0회 또는 인코더 1개로 HiChunk급"이라는 주장이 성립하고, 실패하면 그 실패 자체가 "구조 신호 품질이 계층 RAG의 상한"이라는 정직한 한계 서술이 됩니다.
