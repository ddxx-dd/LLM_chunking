# 보정 0 엄격 검증(보류 표본, 갈리는 자리 전수 판정)

판정: 1 진짜 경계 / 0 아님 / 2 근접(지금 분리기가 진짜 경계 바로 앞 문장부호 머리 앞에서 자름: 'like. ‖ ... sooner', 'attack. ‖ :194 A tank').
엄격 채점은 근접을 '아님'(0), 너그러운 채점은 근접을 '진짜'(1)로 본다. 너그러운 채점이 지금 분리기에 유리하다.

## 엄격(근접 = 아님)

| 데이터셋 | 문단 | 지금 경계 | 갈리는 자리 | 지금만 맞음 b | 보정만 맞음 c | 부호 검정 p | 가짜 경계에서 자름: 지금 → 보정 | 진짜 경계를 놓침: 지금 → 보정 |
|---|---|---|---|---|---|---|---|---|
| vectara | 6,000 | 13,476 | 394 | 7 | 387 | 1.4e-104 | 383 → 7 | 4 → 0 |
| docx_corpus | 6,000 | 8,360 | 23 | 0 | 23 | 2.4e-07 | 18 → 0 | 5 → 0 |
| narrativeqa | 1,870 | 3,551 | 2 | 0 | 2 | 0.5 | 2 → 0 | 0 → 0 |
| hotpotqa | 6,000 | 35,228 | 298 | 1 | 297 | 1.2e-87 | 193 → 1 | 104 → 0 |
| 합계 | 19,870 | 60,615 | 717 | 8 | 709 | 4.9e-198 | 596 → 8 | 113 → 0 |

## 너그러움(근접 = 진짜, 지금 분리기에 유리)

| 데이터셋 | 문단 | 지금 경계 | 갈리는 자리 | 지금만 맞음 b | 보정만 맞음 c | 부호 검정 p | 가짜 경계에서 자름: 지금 → 보정 | 진짜 경계를 놓침: 지금 → 보정 |
|---|---|---|---|---|---|---|---|---|
| vectara | 6,000 | 13,476 | 394 | 11 | 383 | 3.9e-98 | 379 → 7 | 4 → 4 |
| docx_corpus | 6,000 | 8,360 | 23 | 5 | 18 | 0.011 | 13 → 0 | 5 → 5 |
| narrativeqa | 1,870 | 3,551 | 2 | 0 | 2 | 0.5 | 2 → 0 | 0 → 0 |
| hotpotqa | 6,000 | 35,228 | 298 | 121 | 177 | 0.0014 | 73 → 1 | 104 → 120 |
| 합계 | 19,870 | 60,615 | 717 | 137 | 580 | 1.1e-65 | 467 → 8 | 113 → 129 |

b·c: 갈리는 자리에서 한쪽만 맞은 수(같은 자리는 양쪽이 똑같아 우열에 영향 없음). 부호 검정: b와 c가 반반일 때 이만큼 치우칠 확률(양측).

## 보정이 틀린 자리 - 엄격(보정만 자른 가짜 경계 + 지금만 자른 진짜 경계) (8)

- [148 vectara new만 자름] `j“1 Y ˚ i,jxDi,j, Cxky “ Nr ÿ i,j“1 xDi,j, CxkYi,jy “ C » ——– Dp1,1q k . . .  ‖ Dp1,Nrq k ... ... . . . DpNr,1q k . . . DpNr,Nrq k fi ffiffifl , » ——–`
- [149 vectara new만 자름] ` Nr ÿ i,j“1 xDi,j, CxkYi,jy “ C » ——– Dp1,1q k . . . Dp1,Nrq k ... ... . . .  ‖ DpNr,1q k . . . DpNr,Nrq k fi ffiffifl , » ——– CxkY1,1 . . . CxkY1,Nr `
- [150 vectara new만 자름] `j, CxkYi,jy “ C » ——– Dp1,1q k . . . Dp1,Nrq k ... ... . . . DpNr,1q k . . .  ‖ DpNr,Nrq k fi ffiffifl , » ——– CxkY1,1 . . . CxkY1,Nr ... ... . . . Cx`
- [151 vectara new만 자름] `k ... ... . . . DpNr,1q k . . . DpNr,Nrq k fi ffiffifl , » ——– CxkY1,1 . . .  ‖ CxkY1,Nr ... ... . . . CxkYNr,1 . . . CxkYNr,Nr fi ffiffifl G “ xDk, C`
- [152 vectara new만 자름] ` k . . . DpNr,Nrq k fi ffiffifl , » ——– CxkY1,1 . . . CxkY1,Nr ... ... . . .  ‖ CxkYNr,1 . . . CxkYNr,Nr fi ffiffifl G “ xDk, Cxk b Yy , (135) where Y`
- [153 vectara new만 자름] `rq k fi ffiffifl , » ——– CxkY1,1 . . . CxkY1,Nr ... ... . . . CxkYNr,1 . . .  ‖ CxkYNr,Nr fi ffiffifl G “ xDk, Cxk b Yy , (135) where Y i,j is the p i`
- [310 vectara new만 자름] `672740 0 . 028854 0 . 363228 0 . 046930 0 . 888248 0 . 055413 0 . 199745 0 . 783556 0 . 629825 0 . 331460 . .  ‖ (S10)`
- [666 hotpotqa new만 자름] ` ⏎ The Indispensable Oscar Wilde (1950) editor ⏎ Portrait of a Genius, But . . .  ‖ (The Life of D.H. Lawrence, 1885–1930) (1950) ⏎ D.H. Lawrence: An Apprec`

## 근접 - 보정이 근처 진짜 경계를 아예 잃은 곳(보정이 머리 뒤에서도 안 자름) (16)

- [421 hotpotqa old만 자름] `han the court first seised to determine whether the latter has jurisdiction". ‖ : §48  Even though the Austrian court was consistent with the parties `
- [438 hotpotqa old만 자름] `n's books co-authored with Tyler (Tumble Tower and Timothy Tugbottom Says No! ‖ ).Tyler resides in the Roland Park neighborhood of Baltimore, Maryland`
- [443 hotpotqa old만 자름] `mortar rounds and grenades upon the Americans advancing up the forward slope. ‖ : 184–194 A tank assault to achieve breakthrough by outflanking Kakazu`
- [481 hotpotqa old만 자름] `for daily use and deepfreeze preservation are inventions of permanent value.  ‖ ... [O]ne can hardly doubt that if biotechnic criteria were heeded, ra`
- [482 hotpotqa old만 자름] `h can be activated once they have seen what the extrafamilial world is like.  ‖ ... sooner or later a need to be with people who are really familiar –`
- [504 hotpotqa old만 자름] `of jurisdiction clauses "may necessitate delicate and costly investigations". ‖ : §26  As a result, although unlikely, there is still a risk that two `
- [529 hotpotqa old만 자름] ` According to contestant Patricia Robins, "We were calling him Les Stroodle.  ‖ ...at first we all thought he was kind of a jerk, just because of his `
- [550 hotpotqa old만 자름] `f that machine to the full extent to which it can be used in point of time.   ‖ . . . [I]n the essential nature of things, when the patentee, or the p`
- [551 hotpotqa old만 자름] `t a desperate man with a violent past" and that "he was just another gunman.  ‖ ... the symbol (flag) rewrote Monis's violent past and gave grammar to`
- [557 hotpotqa old만 자름] `. ⏎ William Thon (c.1950-51), National Academy of Design Museum, New York City. ‖ : 199  ⏎ A. Dayton Oliphant (1958), New Jersey State Capitol, Trenton. J`
- [578 hotpotqa old만 자름] `he second was to be Small Wonder, a film in which Lancaster would not appear. ‖ )It was originally a Western story by James Warner Bellah and Willis G`
- [581 hotpotqa old만 자름] ` said that in negotiations, "[W]e want to try and talk to the hostage-taker.  ‖ ...[W]e want to find out why he's there, why is he doing this, and we `
- [585 hotpotqa old만 자름] `Hope (and for tossing anything that displeased them into the Delaware River). ‖ : 45, n.24  From his wheelchair, Folinsbee could manage "paintings as `
- [617 hotpotqa old만 자름] `n prefixes, for example "mS33" for MRPS33: Table S3,S4  and "cL37" for PSRP5. ‖ : Table S2,S3  (See the two proceeding citations, also partially by Ba`
- [628 hotpotqa old만 자름] `cape disguised at citizens, they inflicted vengeance without discrimination.  ‖ ... the victims, almost without exception, were soldiers wearing the s`
- [632 hotpotqa old만 자름] ` Baldwin's real-life political plans. (He was considering running for office. ‖ )The episode was nominated for Primetime Emmy Awards, winning one. Tin`
