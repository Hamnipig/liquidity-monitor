# 유동성·신용 모니터 (일간)

업로드한 12개 패널 모니터를 원천 데이터로 매일 재생성합니다.
출력: `output/monitor_YYYYMMDD.png` (4×3 차트), `.txt` (텍스트 요약), `.csv` (지표 테이블)

## 1. 설치 (최초 1회)
```
pip install pandas numpy matplotlib requests yfinance
```
`.env.example` → `.env` 로 복사 후 API 키 입력 (ECOS·KRX 무료 발급).

```
python liquidity_credit_monitor.py --demo   # 가상데이터로 레이아웃 확인
python liquidity_credit_monitor.py          # 실데이터
python liquidity_credit_monitor.py --telegram
```

## 2. 지표·원천 매핑

| # | 지표 | 산식 | 원천 (코드) | 빈도 |
|---|---|---|---|---|
| 1 | 회사채 AA- − 국고채 3년 | AA-(3Y) − KTB3Y | ECOS 817Y002 (010300000, 010200000) | 일 |
| 2 | 회사채 BBB- − 국고채 3년 | BBB-(3Y) − KTB3Y | ECOS 817Y002 (010320000) | 일 |
| 3 | CP 91일 − CD 91일 | CP91 − CD91 | ECOS 817Y002 (010503000, 010502000) | 일 |
| 4 | 국고채 10년 − 3년 | KTB10Y − KTB3Y | ECOS 817Y002 (010210000) | 일 |
| 5 | 미국 HY 스프레드 | ICE BofA US HY OAS | FRED `BAMLH0A0HYM2` | 일 |
| 6 | 미국 IG 스프레드 | ICE BofA US Corp OAS | FRED `BAMLC0A0CM` | 일 |
| 7 | 미국 순유동성 ($B) | 연준총자산 − TGA − 역레포 | FRED `WALCL`, `WTREGEN`(주간) / `RRPONTSYD`(일) | 일(주간값 ffill) |
| 8 | 미국 10년 − 2년 | | FRED `T10Y2Y` | 일 |
| 9 | VIX | | Yahoo `^VIX` (CBOE) | 일 |
| 10 | VIX / VIX3M | | Yahoo `^VIX`, `^VIX3M` | 일 |
| 11 | MOVE | | Yahoo `^MOVE` (ICE) | 일 |
| 12 | VKOSPI | 코스피200 변동성지수 | KRX Open API 파생상품지수 시세 | 일 |
| 13 | 원/달러 환율 | 매매기준율 | ECOS 731Y001 (0000001) | 일 |
| 14 | 신용거래융자 잔고 (조원) | 코스피+코스닥 | 금투협 FreeSIS STATSCU0100000070BO | 일 (T+1) |
| 15 | 신용잔고 / 투자자예탁금 (%) | 14 ÷ 예탁금 | FreeSIS 70BO ÷ STATSCU0100000060BO | 일 (T+1) |
| 16 | 반대매매 금액 (억원) | 위탁매매 미수금 대비 실제 반대매매 | FreeSIS STATSCU0100000060BO | 일 (T+1) |

**주의**
- FRED의 ICE BofA OAS 시리즈는 라이선스 사유로 공개 이력이 최근 수년치로 제한됩니다(1년 창에는 문제 없음).
- 순유동성은 WALCL·TGA가 수요일 기준 주간 데이터라 일간 변동은 주로 역레포가 만듭니다. 원본 차트의 계단 모양이 이 때문입니다.
- 한국 금리는 금투협 최종호가수익률을 ECOS가 게시하는 값이며, 당일분은 보통 오후 늦게 반영됩니다.
- KRX API는 하루치씩 조회하므로 첫 실행 시 1년치(약 250회 호출)를 받아 `data/vkospi_cache.csv`에 쌓고, 이후엔 신규 일자만 받습니다.

## 3. 경보 규칙 (원본 범례 "1년 백분위 90% 이상 · 변동성 절대수준 초과"를 따름)

| 지표 | 규칙 |
|---|---|
| 신용·단기자금 스프레드(1,2,3,5,6) | 1년 백분위 ≥ 90% |
| 장단기 금리차(4,8), 순유동성(7) | 1년 백분위 ≤ 10% |
| VIX / VIX·VIX3M / VKOSPI | 절대수준 25 / 1.0 / 30 이상 (빨간 점선) |
| MOVE | 백분위 ≥ 90% 또는 130 이상 |

원본 이미지에서 빨간 점선 위치(VIX 25, VIX/VIX3M 1.0, MOVE 130, VKOSPI 30)와 경보 판정(예: 국고채 10-3년 백분위 2%, 미국 10-2년 5% → 경보, AA- 83% → 정상)으로 역산한 규칙입니다. 스크립트 상단 `INDICATORS`에서 자유롭게 바꿀 수 있습니다.

## 4. 매일 자동 실행
**Windows**: 작업 스케줄러 → 기본 작업 만들기 → 매일 08:00 (권장: 미국 마감·FRED 갱신 후) → 프로그램 `run_daily.bat`
**macOS/Linux**: `crontab -e` → `0 8 * * 1-5 cd /경로 && python3 liquidity_credit_monitor.py --telegram`

한국 지표까지 당일값으로 받으려면 18:00 경 한 번 더 돌리면 됩니다.
