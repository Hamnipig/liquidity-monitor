"""공공데이터포털 금투협 종합통계 API 응답 구조 확인용 (값은 공개 통계, 키는 출력하지 않음)."""
import os, json, requests
KEY = os.environ["DATA_GO_KR_KEY"].strip()
BASE = "https://apis.data.go.kr/1160100/service/GetKofiaStatisticsInfoService"
for op in ("getGrantingOfCreditBalanceInfo", "getSecuritiesMarketTotalCapitalInfo"):
    for extra in ({"beginBasDt": "20261101", "endBasDt": "20261130"}, {}):
        p = dict(serviceKey=KEY, resultType="json", numOfRows=5, pageNo=1, **extra)
        try:
            r = requests.get(f"{BASE}/{op}", params=p, timeout=60)
            txt = r.text.replace(KEY, "***")
            print(f"\n=== {op} {extra} → HTTP {r.status_code}")
            try:
                js = r.json()
                body = js.get("response", {}).get("body", {})
                print("header:", js.get("response", {}).get("header"), "totalCount:", body.get("totalCount"))
                items = body.get("items", {}).get("item", [])
                items = items if isinstance(items, list) else [items]
                for it in items[:5]:
                    print(json.dumps(it, ensure_ascii=False))
            except ValueError:
                print(txt[:800])
        except Exception as e:
            print(op, "실패:", type(e).__name__, str(e).replace(KEY, "***")[:300])
# 가장 오래된 날짜 확인
for op in ("getGrantingOfCreditBalanceInfo", "getSecuritiesMarketTotalCapitalInfo"):
    p = dict(serviceKey=KEY, resultType="json", numOfRows=3, pageNo=1, endBasDt="20000131")
    try:
        r = requests.get(f"{BASE}/{op}", params=p, timeout=60); b = r.json()["response"]["body"]
        print(f"\n{op} ~2000-01: totalCount {b.get('totalCount')}", json.dumps(b.get("items"), ensure_ascii=False)[:400])
    except Exception as e:
        print(op, "이력 확인 실패:", type(e).__name__)
