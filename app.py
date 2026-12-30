import os
import streamlit as st
import pandas as pd

st.set_page_config(page_title="台股 AI 趨勢戰情看板", layout="wide")

# 自訂 4 個子頁籤的顏色區隔（平時柔和底色＋框線，點選後變實心深色＋白字）
st.markdown("""
<style>
div[data-baseweb="tab-list"] {
    gap: 8px;
    flex-wrap: wrap;
    border-bottom: none;
    padding-bottom: 6px;
}

div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
    border-radius: 8px;
    padding: 6px 14px;
    border: 1.5px solid transparent;
    height: auto;
    transition: all 0.15s ease;
}

div[data-baseweb="tab-list"] button[data-baseweb="tab"]:hover {
    filter: brightness(0.95);
}

div[data-baseweb="tab-list"] button[data-baseweb="tab"] p {
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    margin: 0 !important;
}

/* 隱藏預設的紅色底線，避免與彩色頁籤衝突 */
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* 1. 主控總監戰情摘要 — 藍色 */
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1) {
    background-color: #E8F1FD !important;
    border-color: #93C5FD !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1),
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1) p {
    color: #1D4ED8 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1)[aria-selected="true"] {
    background-color: #2563EB !important;
    border-color: #2563EB !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1)[aria-selected="true"],
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(1)[aria-selected="true"] p {
    color: #FFFFFF !important;
}

/* 2. 財報量化分析師 — 綠色 */
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2) {
    background-color: #E8F8F0 !important;
    border-color: #6EE7B7 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2),
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2) p {
    color: #047857 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2)[aria-selected="true"] {
    background-color: #059669 !important;
    border-color: #059669 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2)[aria-selected="true"],
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(2)[aria-selected="true"] p {
    color: #FFFFFF !important;
}

/* 3. 質化情報研究員 — 紫色 */
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3) {
    background-color: #F3EFFE !important;
    border-color: #C4B5FD !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3),
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3) p {
    color: #6D28D9 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3)[aria-selected="true"] {
    background-color: #7C3AED !important;
    border-color: #7C3AED !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3)[aria-selected="true"],
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(3)[aria-selected="true"] p {
    color: #FFFFFF !important;
}

/* 4. 原始新聞探針清單 — 橘色 */
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4) {
    background-color: #FFF4E5 !important;
    border-color: #FCD34D !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4),
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4) p {
    color: #B45309 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4)[aria-selected="true"] {
    background-color: #D97706 !important;
    border-color: #D97706 !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4)[aria-selected="true"],
div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-of-type(4)[aria-selected="true"] p {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

# 部署至雲端時，自動將 Secrets 寫入環境變數（在 Colab 內會自動略過）
try:
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "FINMIND_TOKEN"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

if os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

@st.cache_resource(show_spinner=False)
def load_pipeline():
    """延遲載入並快取 LangGraph 工作流，讓首頁秒開且避免每次操作重新載入"""
    from agent_graph import run_stock_pipeline
    return run_stock_pipeline

st.title("台股趨勢股 AI Agent 戰情看板")
st.caption("架構：FinMind 量化引擎 + Google News 質化探針 + LangGraph 多代理人研判")

with st.sidebar:
    st.header("監控清單設定")
    tickers_input = st.text_area(
        "輸入股票代號（以逗號或換行分隔）",
        value="2330, 3017, 1513",
        height=120
    )
    run_btn = st.button("啟動 AI Agent 批次研判", type="primary", use_container_width=True)

if run_btn:
    tickers = [t.strip() for t in tickers_input.replace("\n", ",").split(",") if t.strip()]
    if not tickers:
        st.warning("請先輸入至少一檔股票代號。")
    else:
        with st.spinner("首次載入 AI 分析引擎中..."):
            run_stock_pipeline = load_pipeline()

        results = []
        progress = st.progress(0)
        status_text = st.empty()

        for idx, sid in enumerate(tickers):
            status_text.info(f"正在執行 AI Agent 工作流：{sid} ({idx+1}/{len(tickers)})...")
            res = run_stock_pipeline(sid)
            results.append(res)
            progress.progress((idx + 1) / len(tickers))

        status_text.success("所有標的研判完成！")

        st.subheader("1. 量化指標與五維度評分總覽")
        summary_rows = []
        for r in results:
            q = r["quant_data"]
            if "error" not in q:
                summary_rows.append({
                    "代號": q["stock_id"],
                    "名稱": q["stock_name"],
                    "產業": q["industry"],
                    "收盤價": q["close"],
                    "20MA": q["ma20"],
                    "60MA乖離(%)": q["bias60_pct"],
                    "營收YoY(%)": q["rev_yoy_pct"],
                    "營收MoM(%)": q["rev_mom_pct"],
                    "毛利連2季升": "是" if q["gm_improve_2q"] else "否",
                    "營業現金流>0": "是" if q["ocf_positive"] else "否",
                    "近10日外資(張)": q["foreign_10d_lots"],
                    "近10日投信(張)": q["trust_10d_lots"],
                    "近10日融資增減(張)": q["margin_diff_10d_lots"],
                    "基礎評分": q["quant_score"]
                })
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        st.subheader("2. 各股 AI 戰情研判報告")
        for r in results:
            q = r["quant_data"]
            title_label = f"{q.get('stock_id')} {q.get('stock_name', '')} ｜ 量化基礎分：{q.get('quant_score', 0)} 分"
            with st.expander(title_label, expanded=True):
                tab1, tab2, tab3, tab4 = st.tabs(["主控總監戰情摘要", "財報量化分析師", "質化情報研究員", "原始新聞探針清單"])
                with tab1:
                    st.markdown(r["final_briefing"])
                with tab2:
                    st.markdown(r["quant_report"])
                with tab3:
                    st.markdown(r["qual_report"])
                with tab4:
                    if r["news_list"]:
                        st.dataframe(pd.DataFrame(r["news_list"]), use_container_width=True)
                    else:
                        st.write("無相關新聞")
