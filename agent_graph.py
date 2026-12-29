import json
from typing import TypedDict, List, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from tools import get_stock_quant_metrics, search_google_news_probe

# 初始化 Gemini 模型 (速度最快、適合多節點串接)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)

# ======================================================================
# 1. 定義工作流共享狀態 (State)
# ======================================================================
class StockAnalysisState(TypedDict):
    stock_id: str
    quant_data: Dict[str, Any]
    news_list: List[Dict[str, str]]
    quant_report: str
    qual_report: str
    final_briefing: str

# ======================================================================
# 2. 第二階段：三大專屬角色 System Prompts
# ======================================================================
QUANT_ANALYST_PROMPT = """你是一位專精台股基本面與籌碼結構的「財報與量化分析師」。
請保持客觀中立，僅依據提供的 JSON 量化數據進行結構化診斷（嚴禁編造未提供的數字）：
1. 【成長與獲利品質】：檢視近3月營收 YoY 是否維持 20% 以上、MoM 是否連增、毛利率是否連兩季改善、營業現金流是否為正。
2. 【籌碼集中度與位階】：檢視外資與投信近10日動向是否與「融資餘額增減」背離（例如外資買超但融資同步大增，需警示短線籌碼凌亂），並評估目前股價相對於 20MA 與 60MA 乖離率的位階。
3. 【量化缺口總結】：用 2 句話指出目前五維度評分中最強與最弱的項目。"""

QUAL_RESEARCHER_PROMPT = """你是一位專注於產業供應鏈與法說會動態的「質化情報研究員」。
請從提供的近期新聞標題清單中過濾雜訊，客觀萃取以下關鍵情報（若無相關新聞請直接註明「近期無公開報導」，切勿臆測）：
1. 【資本支出與擴產進度】：是否有上修資本支出、建廠或新產能開出訊息。
2. 【設備與產品交期】：交期縮短、拉貨放量或急單訊號。
3. 【客戶與材料驗證】：新產品認證、良率突破或打入新供應鏈進度。
4. 【潛在風險提示】：法說會下修展望、匯損或競爭加劇等負面訊息。"""

ORCHESTRATOR_PROMPT = """你是投資研究團隊的「主控決策總監（Chief Strategist）」。
請整合「財報量化分析師」與「質化情報研究員」的報告，為研究團隊產出一份客觀、中立的【個股戰情看板摘要】：
- **核心結論（1句話）**：給出目前的狀態定位（例如：基本面與題材共振、基本面優但技術面整理、或新聞題材熱但籌碼背離）。
- **多空驗證矩陣**：用條列式對照「量化數據是否支持新聞題材」（例如：新聞喊擴產，但月營收與法人籌碼是否已跟上）。
- **後續追蹤觀察指標**：列出未來 1～2 個月最需要盯緊的 2 個具體觀察點（例如：下月營收 MoM 是否續增、是否帶量站穩月線）。
語氣必須冷靜、專業、中立，不提供任何個人化的買賣操作建議。"""

# ======================================================================
# 3. 第三階段：定義 LangGraph 節點 (Nodes)
# ======================================================================
def node_collect_data(state: StockAnalysisState):
    """節點 1：呼叫 Tools 抓取量化數據與質化新聞"""
    sid = state["stock_id"]
    q_data = get_stock_quant_metrics(sid)
    keyword = f"{sid} {q_data.get('stock_name', '')}".strip()
    news = search_google_news_probe(keyword, max_items=12)
    return {"quant_data": q_data, "news_list": news}

def node_quant_analyst(state: StockAnalysisState):
    """節點 2：財報量化分析師進行解讀"""
    q_data = state["quant_data"]
    if "error" in q_data:
        return {"quant_report": f"數據不足：{q_data['error']}"}
    msg = [
        SystemMessage(content=QUANT_ANALYST_PROMPT),
        HumanMessage(content=f"請分析以下個股量化數據：\n{json.dumps(q_data, ensure_ascii=False, indent=2)}")
    ]
    res = llm.invoke(msg)
    return {"quant_report": res.text}

def node_qual_researcher(state: StockAnalysisState):
    """節點 3：質化情報研究員萃取新聞重點"""
    news = state["news_list"]
    if not news:
        return {"qual_report": "近期未搜尋到與資本支出、交期或驗證相關之公開新聞。"}
    msg = [
        SystemMessage(content=QUAL_RESEARCHER_PROMPT),
        HumanMessage(content=f"標的：{state['stock_id']} {state['quant_data'].get('stock_name', '')}\n新聞清單：\n{json.dumps(news, ensure_ascii=False, indent=2)}")
    ]
    res = llm.invoke(msg)
    return {"qual_report": res.text}

def node_chief_strategist(state: StockAnalysisState):
    """節點 4：主控決策總監綜合研判並產出戰情看板"""
    combined_input = f"""
【標的】{state['stock_id']} {state['quant_data'].get('stock_name', '')} ({state['quant_data'].get('industry', '')})
【五維度系統基礎分】{state['quant_data'].get('quant_score', 0)} / 100 分

=== 財報量化分析師報告 ===
{state['quant_report']}

=== 質化情報研究員報告 ===
{state['qual_report']}
"""
    msg = [
        SystemMessage(content=ORCHESTRATOR_PROMPT),
        HumanMessage(content=combined_input)
    ]
    res = llm.invoke(msg)
    return {"final_briefing": res.text}

# ======================================================================
# 4. 組裝並編譯 LangGraph 工作流
# ======================================================================
workflow = StateGraph(StockAnalysisState)
workflow.add_node("collect_data", node_collect_data)
workflow.add_node("quant_analyst", node_quant_analyst)
workflow.add_node("qual_researcher", node_qual_researcher)
workflow.add_node("chief_strategist", node_chief_strategist)

workflow.add_edge(START, "collect_data")
workflow.add_edge("collect_data", "quant_analyst")
workflow.add_edge("quant_analyst", "qual_researcher")
workflow.add_edge("qual_researcher", "chief_strategist")
workflow.add_edge("chief_strategist", END)

stock_agent_app = workflow.compile()

def run_stock_pipeline(stock_id: str) -> StockAnalysisState:
    """提供給外部介面呼叫的單一入口函式"""
    initial_state = {
        "stock_id": stock_id,
        "quant_data": {},
        "news_list": [],
        "quant_report": "",
        "qual_report": "",
        "final_briefing": ""
    }
    return stock_agent_app.invoke(initial_state)
