"""Streamlit dashboard for the CPG Sales Intelligence Platform (Step 10).

Four tabs over the FastAPI backend: **Metrics** (totals, by-category/region, daily trend),
**Forecast** (revenue projection vs. interval + backtest), **Trend Summary** (LLM narrative),
and **Ask** (natural-language Q&A). The UI is a pure client — every number comes from an API
call, nothing is computed here — so the dashboard can't drift from what the service returns.

Point it at a different backend with the sidebar "API URL" (or the ``CPG_API_URL`` env var).
Run:  ``uv run streamlit run src/ui/app.py``   (needs the API up: ``uvicorn src.api.main:app``)
"""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

DEFAULT_API = os.environ.get("CPG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="CPG Sales Intelligence", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# Tiny API client (all HTTP lives here; the tabs just render)
# --------------------------------------------------------------------------- #


def _get(base: str, path: str, **params):
    r = requests.get(
        f"{base}{path}",
        params={k: v for k, v in params.items() if v not in (None, "All")},
        timeout=120,
    )
    return r


def _post(base: str, path: str, payload: dict):
    return requests.post(f"{base}{path}", json=payload, timeout=180)


@st.cache_data(ttl=30)
def fetch_health(base: str) -> dict:
    return _get(base, "/health").json()


@st.cache_data(ttl=30)
def fetch_dimensions(base: str) -> dict:
    return _get(base, "/dimensions").json()


def _error_text(resp) -> str:
    try:
        return resp.json().get("detail", resp.text)
    except Exception:  # noqa: BLE001
        return resp.text


# --------------------------------------------------------------------------- #
# Sidebar — backend + global filters
# --------------------------------------------------------------------------- #

st.sidebar.title("📊 CPG Sales Intelligence")
base = st.sidebar.text_input("API URL", DEFAULT_API).rstrip("/")

try:
    health = fetch_health(base)
except Exception as e:  # noqa: BLE001
    st.error(
        f"Cannot reach the API at {base}. Start it with "
        "`uv run uvicorn src.api.main:app --reload`.\n\n" + str(e)
    )
    st.stop()

ok = health.get("serving_db_present")
st.sidebar.caption(
    f"{'🟢' if ok else '🔴'} serving DB {'ready' if ok else 'missing'} · "
    f"forecast run {health.get('forecast_run_date') or '—'} · "
    f"LLM {'on' if health.get('llm_enabled') else 'off'}"
)

dims = fetch_dimensions(base)
categories = ["All"] + dims["categories"]
regions = ["All"] + dims["regions"]

st.sidebar.subheader("Filters")
category = st.sidebar.selectbox("Category", categories)
region = st.sidebar.selectbox("Region", regions)
lookback = st.sidebar.slider("Lookback (days)", 7, 365, 90, step=7)
st.sidebar.caption(f"Data range: {dims['date_min']} → {dims['date_max']}")

cat = None if category == "All" else category
reg = None if region == "All" else region

tab_metrics, tab_forecast, tab_summary, tab_ask = st.tabs(
    ["📈 Metrics", "🔮 Forecast", "📝 Trend Summary", "💬 Ask"]
)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

with tab_metrics:
    st.header("Sales metrics")
    resp = _get(base, "/metrics", lookback_days=lookback, category=cat, region=reg)
    if resp.status_code != 200:
        st.error(_error_text(resp))
    else:
        m = resp.json()
        st.caption(
            f"Window {m['window_start']} → {m['window_end']}"
            + (f" · category={cat}" if cat else "")
            + (f" · region={reg}" if reg else "")
        )
        t = m["totals"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Net revenue", f"${t['net_revenue']:,.0f}")
        c2.metric("Units sold", f"{t['total_quantity']:,}")
        c3.metric("Transactions", f"{t['txn_count']:,}")
        promo_pct = 100 * t["promo_txn_count"] / t["txn_count"] if t["txn_count"] else 0
        c4.metric("On promotion", f"{promo_pct:.1f}%")

        ts = pd.DataFrame(m["timeseries"])
        if not ts.empty:
            ts["event_date"] = pd.to_datetime(ts["event_date"])
            st.subheader("Daily net revenue")
            st.line_chart(ts.set_index("event_date")["net_revenue"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("By category")
            bc = pd.DataFrame(m["by_category"])
            if not bc.empty:
                st.bar_chart(bc.set_index("name")["net_revenue"])
        with col_b:
            st.subheader("By region")
            br = pd.DataFrame(m["by_region"])
            if not br.empty:
                st.bar_chart(br.set_index("name")["net_revenue"])


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #

with tab_forecast:
    st.header("Revenue forecast")
    st.caption(
        "Per-series classical model (AutoARIMA) over (category × region); "
        "shaded band = prediction interval."
    )
    horizon = st.slider("Horizon (days ahead)", 7, 28, 14, step=7)
    resp = _get(base, "/forecast", category=cat, region=reg, horizon=horizon)
    if resp.status_code != 200:
        st.error(_error_text(resp))
    else:
        f = resp.json()
        st.caption(f"Run date {f['run_date']} · {f['count']} predictions")
        preds = pd.DataFrame(f["predictions"])
        if preds.empty:
            st.info("No predictions for this filter.")
        else:
            preds["target_date"] = pd.to_datetime(preds["target_date"])
            # Sum across whatever series the filter leaves (e.g. all regions for a category).
            agg = preds.groupby("target_date")[
                ["yhat", "yhat_lower", "yhat_upper"]
            ].sum()
            st.line_chart(agg)
            st.dataframe(
                preds[
                    [
                        "target_date",
                        "category",
                        "region",
                        "horizon",
                        "yhat",
                        "yhat_lower",
                        "yhat_upper",
                    ]
                ].round(0),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Backtest — model vs. baseline")
    mresp = _get(base, "/forecast/metrics")
    if mresp.status_code == 200:
        mm = pd.DataFrame(mresp.json()["metrics"])
        st.caption(
            "Rolling-origin backtest (lower is better). WAPE/MAPE are fractions."
        )
        st.dataframe(mm, use_container_width=True, hide_index=True)
    else:
        st.info(_error_text(mresp))


# --------------------------------------------------------------------------- #
# Trend summary (LLM)
# --------------------------------------------------------------------------- #

with tab_summary:
    st.header("NL trend summary")
    if not health.get("llm_enabled"):
        st.warning(
            "LLM features are off — set GOOGLE_API_KEY / GEMINI_API_KEY where the API runs."
        )
    elif st.button("Generate summary"):
        with st.spinner("Summarizing trends…"):
            resp = _get(base, "/summary")
        if resp.status_code != 200:
            st.error(_error_text(resp))
        else:
            s = resp.json()
            st.caption(f"Window {s['window_start']} → {s['window_end']}")
            st.write(s["text"])
            with st.expander("Underlying aggregates"):
                st.write("By category")
                st.dataframe(
                    pd.DataFrame(s["by_category"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.write("By region")
                st.dataframe(
                    pd.DataFrame(s["by_region"]),
                    use_container_width=True,
                    hide_index=True,
                )


# --------------------------------------------------------------------------- #
# Ask (text-to-SQL Q&A)
# --------------------------------------------------------------------------- #

with tab_ask:
    st.header("Ask a question")
    st.caption("Natural language → guarded read-only SQL over the gold views.")
    if not health.get("llm_enabled"):
        st.warning(
            "LLM features are off — set GOOGLE_API_KEY / GEMINI_API_KEY where the API runs."
        )
    else:
        question = st.text_input(
            "Question",
            placeholder="Which region had the highest net revenue last month?",
        )
        mode = st.radio(
            "Mode",
            ["single", "agent"],
            horizontal=True,
            help="single = one guarded SQL call; agent = ADK loop that can self-correct",
        )
        if st.button("Ask") and question:
            with st.spinner("Thinking…"):
                resp = _post(base, "/ask", {"question": question, "mode": mode})
            if resp.status_code != 200:
                st.error(_error_text(resp))
            else:
                a = resp.json()
                if not a["ok"]:
                    st.error(a.get("error") or "Could not answer that safely.")
                if a.get("answer"):
                    st.success(a["answer"])
                if a.get("sql"):
                    st.code(a["sql"], language="sql")
                if a.get("explanation"):
                    st.caption(a["explanation"])
                if a.get("rows"):
                    st.dataframe(
                        pd.DataFrame(a["rows"]),
                        use_container_width=True,
                        hide_index=True,
                    )
                if a.get("sql_runs"):
                    with st.expander("SQL trace (agent)"):
                        st.json(a["sql_runs"])
