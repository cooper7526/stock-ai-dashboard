import os
import requests
import pandas as pd
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from urllib.parse import quote

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = os.getenv("FINMIND_TOKEN", "")

def _fetch_finmind(dataset: str, stock_id: str, days_back: int = 120) -> pd.DataFrame:
    """統一 FinMind API 請求器"""
    start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
    }
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    try:
        resp = requests.get(FINMIND_URL, params=params, timeout=15).json()
        if resp.get("msg") == "success" and resp.get("data"):
            return pd.DataFrame(resp["data"])
    except Exception as e:
        print(f"[{dataset}] 抓取異常: {e}")
    return pd.DataFrame()

def get_stock_quant_metrics(stock_id: str) -> dict:
    """工具一：抓取個股量化數據並計算五維度評分指標"""
    stock_id = str(stock_id).strip()

    # 1. 基本資料 (名稱與產業)
    df_info = _fetch_finmind("TaiwanStockInfo", stock_id, days_back=1)
    stock_name = str(df_info["stock_name"].iloc[-1]) if not df_info.empty else "未知名稱"
    industry = str(df_info["industry_category"].iloc[-1]) if not df_info.empty else "其他"

    # 2. 股價、20MA、60MA、乖離率與帶量突破月線
    df_price = _fetch_finmind("TaiwanStockPrice", stock_id, days_back=120)
    if len(df_price) < 60:
        return {"error": f"代號 {stock_id} 交易日資料不足 60 天"}

    df_price = df_price.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df_price["MA20"] = df_price["close"].rolling(20).mean()
    df_price["MA60"] = df_price["close"].rolling(60).mean()
    df_price["Vol5Avg"] = df_price["Trading_Volume"].rolling(5).mean().shift(1)

    latest = df_price.iloc[-1]
    prev = df_price.iloc[-2]
    price = float(latest["close"])
    ma20 = float(latest["MA20"])
    ma60 = float(latest["MA60"])
    bias60 = (price - ma60) / ma60
    above_ma20 = bool(price > ma20)
    breakout_ma20 = bool(
        above_ma20
        and (float(prev["close"]) <= float(prev["MA20"]))
        and (float(latest["Trading_Volume"]) > float(latest["Vol5Avg"]) * 1.2)
    )

    # 3. 本益比與 ROE 估算 (PBR / PER)
    df_per = _fetch_finmind("TaiwanStockPER", stock_id, days_back=20)
    if not df_per.empty and "date" in df_per.columns:
        df_per = df_per.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    per = float(df_per["PER"].iloc[-1]) if not df_per.empty else 0.0
    pbr = float(df_per["PBR"].iloc[-1]) if not df_per.empty else 0.0
    roe = (pbr / per) if (per > 0 and pbr > 0) else 0.0

    # 4. 月營收動能 (排序去重 + 以去年同月精準配對計算 YoY)
    df_rev = _fetch_finmind("TaiwanStockMonthRevenue", stock_id, days_back=550)
    rev_yoy, rev_mom, yoy_3m_over20, mom_3m_grow = 0.0, 0.0, False, False
    if not df_rev.empty:
        if {"revenue_year", "revenue_month"}.issubset(df_rev.columns):
            df_rev = (
                df_rev.assign(
                    revenue_year=df_rev["revenue_year"].astype(int),
                    revenue_month=df_rev["revenue_month"].astype(int),
                    revenue=df_rev["revenue"].astype(float),
                )
                .drop_duplicates(subset=["revenue_year", "revenue_month"], keep="last")
                .sort_values(["revenue_year", "revenue_month"])
                .reset_index(drop=True)
            )
            rev_map = {
                (int(row["revenue_year"]), int(row["revenue_month"])): float(row["revenue"])
                for _, row in df_rev.iterrows()
            }
            if len(df_rev) >= 4:
                last_r = df_rev.iloc[-1]
                ly, lm = int(last_r["revenue_year"]), int(last_r["revenue_month"])

                def _shift_ym(y, m, offset):
                    total = y * 12 + (m - 1) + offset
                    return total // 12, (total % 12) + 1

                def _calc_yoy(offset):
                    y, m = _shift_ym(ly, lm, offset)
                    cur_v = rev_map.get((y, m))
                    prev_v = rev_map.get((y - 1, m))
                    if cur_v is not None and prev_v is not None and prev_v > 0:
                        return (cur_v - prev_v) / prev_v
                    return None

                y0, y1, y2 = _calc_yoy(0), _calc_yoy(-1), _calc_yoy(-2)
                rev_yoy = y0 if y0 is not None else 0.0
                yoy_3m_over20 = bool(all(v is not None and v > 0.20 for v in (y0, y1, y2)))

                m_vals = [rev_map.get(_shift_ym(ly, lm, o)) for o in (0, -1, -2, -3)]
                if m_vals[0] is not None and m_vals[1] is not None and m_vals[1] > 0:
                    rev_mom = (m_vals[0] - m_vals[1]) / m_vals[1]
                if all(v is not None for v in m_vals):
                    mom_3m_grow = bool(m_vals[0] > m_vals[1] > m_vals[2] > m_vals[3])
        elif len(df_rev) >= 16:
            df_rev = df_rev.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            revs = df_rev["revenue"].astype(float).tolist()
            rev_yoy = (revs[-1] - revs[-13]) / revs[-13] if revs[-13] > 0 else 0.0
            rev_mom = (revs[-1] - revs[-2]) / revs[-2] if revs[-2] > 0 else 0.0
            y1 = (revs[-2] - revs[-14]) / revs[-14] if revs[-14] > 0 else 0.0
            y2 = (revs[-3] - revs[-15]) / revs[-15] if revs[-15] > 0 else 0.0
            yoy_3m_over20 = bool((rev_yoy > 0.20) and (y1 > 0.20) and (y2 > 0.20))
            mom_3m_grow = bool(revs[-1] > revs[-2] > revs[-3] > revs[-4])

    # 5. 損益表 (EPS 與毛利率連續兩季改善，依日期對齊)
    df_fin = _fetch_finmind("TaiwanStockFinancialStatements", stock_id, days_back=550)
    latest_eps, cum_eps, gm_improve_2q = 0.0, 0.0, False
    if not df_fin.empty:
        df_fin = df_fin.drop_duplicates(subset=["date", "type"], keep="last").sort_values("date")
        eps_s = df_fin[df_fin["type"] == "EPS"]["value"].astype(float).tolist()
        if eps_s:
            latest_eps = eps_s[-1]
            cum_eps = sum(eps_s[-4:])
        rev_by_d = df_fin[df_fin["type"] == "Revenue"].set_index("date")["value"].astype(float)
        gp_by_d = df_fin[df_fin["type"] == "GrossProfit"].set_index("date")["value"].astype(float)
        common_d = sorted(set(rev_by_d.index) & set(gp_by_d.index))
        if len(common_d) >= 3:
            last3 = common_d[-3:]
            if all(rev_by_d[d] > 0 for d in last3):
                gms = [float(gp_by_d[d] / rev_by_d[d]) for d in last3]
                gm_improve_2q = bool(gms[2] > gms[1] > gms[0])

    # 6. 現金流量表 (最新營業活動現金流是否為正)
    df_cf = _fetch_finmind("TaiwanStockCashFlowsStatement", stock_id, days_back=450)
    ocf_positive = False
    if not df_cf.empty:
        df_cf = df_cf.drop_duplicates(subset=["date", "type"], keep="last").sort_values("date")
        ocf_s = df_cf[df_cf["type"] == "CashFlowsFromOperatingActivities"]["value"].astype(float).tolist()
        if ocf_s:
            ocf_positive = bool(ocf_s[-1] > 0)

    # 7. 近 10 個交易日外資與投信買賣超 (張)
    df_inst = _fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", stock_id, days_back=25)
    fi_10d, it_10d = 0, 0
    if not df_inst.empty:
        recent_dates = sorted(df_inst["date"].unique())[-10:]
        sub = df_inst[df_inst["date"].isin(recent_dates)]
        fi_sub = sub[sub["name"].str.contains("Foreign|外資", case=False, na=False)]
        it_sub = sub[sub["name"].str.contains("Investment|投信", case=False, na=False)]
        fi_10d = int(round((fi_sub["buy"].sum() - fi_sub["sell"].sum()) / 1000))
        it_10d = int(round((it_sub["buy"].sum() - it_sub["sell"].sum()) / 1000))

    # 8. 近 10 個交易日融資餘額增減 (張)
    df_margin = _fetch_finmind("TaiwanStockMarginPurchaseShortSale", stock_id, days_back=25)
    margin_diff_10d = None
    if len(df_margin) >= 2:
        df_margin = df_margin.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        sub_m = df_margin.tail(10)
        margin_diff_10d = int(sub_m["MarginPurchaseTodayBalance"].iloc[-1] - sub_m["MarginPurchaseYesterdayBalance"].iloc[0])

    # 計算五維度基礎分 (滿分 100)
    score = 0
    score += 20 if yoy_3m_over20 else (12 if (rev_yoy > 0.1 or mom_3m_grow) else 0)
    score += 20 if gm_improve_2q else 0
    score += 20 if (ocf_positive and latest_eps > 0) else (10 if latest_eps > 0 else 0)
    score += 20 if ((fi_10d > 0 or it_10d > 0) and (margin_diff_10d is None or margin_diff_10d <= 0)) else (14 if (fi_10d > 0 or it_10d > 100) else 0)
    score += 20 if breakout_ma20 else (15 if above_ma20 else (8 if bias60 <= -0.05 else 0))

    return {
        "stock_id": stock_id,
        "stock_name": stock_name,
        "industry": industry,
        "close": round(price, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "bias60_pct": round(bias60 * 100, 2),
        "above_ma20": above_ma20,
        "breakout_ma20": breakout_ma20,
        "per": round(per, 2),
        "roe_pct": round(roe * 100, 2),
        "rev_yoy_pct": round(rev_yoy * 100, 2),
        "rev_mom_pct": round(rev_mom * 100, 2),
        "yoy_3m_over20": yoy_3m_over20,
        "mom_3m_grow": mom_3m_grow,
        "latest_eps": round(latest_eps, 2),
        "cum_eps": round(cum_eps, 2),
        "gm_improve_2q": gm_improve_2q,
        "ocf_positive": ocf_positive,
        "foreign_10d_lots": fi_10d,
        "trust_10d_lots": it_10d,
        "margin_diff_10d_lots": margin_diff_10d,
        "quant_score": score,
    }

def search_google_news_probe(keyword: str, max_items: int = 12) -> list:
    """工具二：Google News RSS 質化情報探針（自動放寬關鍵字＋加強容錯）"""
    parts = keyword.strip().split()
    ticker_only = parts[0] if parts else keyword.strip()
    rest_name = " ".join(parts[1:]).strip()
    name_only = rest_name if (rest_name and rest_name != "未知名稱") else keyword.strip()

    queries = [
        f"{name_only} (資本支出 OR 擴產 OR 法說 OR 交期 OR 驗證)",
        f"{name_only} {ticker_only}".strip(),
        name_only,
    ]
    seen_q = set()
    unique_queries = [q for q in queries if q and not (q in seen_q or seen_q.add(q))]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
    }

    for q in unique_queries:
        url = f"https://news.google.com/rss/search?q={quote(q)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                print(f"[Google News] HTTP {resp.status_code} (query={q})")
                continue
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")[:max_items]
            if items:
                results = []
                for item in items:
                    title = item.findtext("title", default="").strip()
                    pub_date = item.findtext("pubDate", default="").strip()
                    link = item.findtext("link", default="").strip()
                    source_el = item.find("source")
                    source = source_el.text.strip() if source_el is not None else "Google News"
                    results.append({
                        "pub_date": pub_date[:16],
                        "title": title,
                        "source": source,
                        "link": link,
                    })
                return results
            else:
                print(f"[Google News] 回傳 0 筆，自動放寬查詢 (query={q})")
        except Exception as e:
            print(f"[Google News] 抓取異常 (query={q}): {e}")
    return []
