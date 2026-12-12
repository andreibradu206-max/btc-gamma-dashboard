
import math
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = "https://www.deribit.com/api/v2/public"

st.set_page_config(
    page_title="BTC Gamma Exposure",
    page_icon="₿",
    layout="wide"
)

st.title("₿ Bitcoin Gamma Exposure Dashboard")
st.caption("Deribit options data | OI-based GEX model")

st.warning(
    "Important: Deribit open interest is reported with an 8-hour delay. "
    "Dealer positions are not publicly observable. This dashboard uses "
    "an explicit model assumption: calls positive, puts negative. "
    "These are estimates, not verified dealer positions."
)

def api_call(endpoint, params):
    response = requests.get(
        f"{API}/{endpoint}",
        params=params,
        timeout=20
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(data["error"].get("message", "Deribit API error"))
    return data["result"]


@st.cache_data(ttl=60)
def get_market_data():
    index = api_call(
        "get_index_price",
        {"index_name": "btc_usd"}
    )
    spot = float(index["index_price"])

    instruments = api_call(
        "get_instruments",
        {"currency": "BTC", "kind": "option", "expired": "false"}
    )

    summaries = api_call(
        "get_book_summary_by_currency",
        {"currency": "BTC", "kind": "option"}
    )

    instrument_map = {
        item["instrument_name"]: item
        for item in instruments
    }

    rows = []
    now = datetime.now(timezone.utc)

    for item in summaries:
        name = item.get("instrument_name", "")
        meta = instrument_map.get(name)

        if not meta or not item.get("open_interest"):
            continue

        match = re.match(
            r"BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-(C|P)$",
            name
        )
        if not match:
            continue

        expiry_text, strike_text, option_type = match.groups()

        try:
            expiry = datetime.strptime(
                expiry_text, "%d%b%y"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            continue

        seconds = (expiry - now).total_seconds()
        if seconds <= 0:
            continue

        strike = float(strike_text)
        oi = float(item["open_interest"])
        iv = float(item.get("mark_iv") or 0) / 100
        contract_size = float(meta.get("contract_size") or 1)

        if iv <= 0:
            continue

        rows.append({
            "instrument": name,
            "expiry": expiry,
            "strike": strike,
            "type": option_type,
            "oi": oi,
            "iv": iv,
            "T": seconds / (365.25 * 24 * 3600),
            "contract_size": contract_size
        })

    if not rows:
        raise RuntimeError("No usable BTC options data returned.")

    return spot, pd.DataFrame(rows)


def normal_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def option_gamma(spot, strike, t, iv):
    if spot <= 0 or strike <= 0 or t <= 0 or iv <= 0:
        return 0.0

    d1 = (
        math.log(spot / strike) + 0.5 * iv * iv * t
    ) / (iv * math.sqrt(t))

    return normal_pdf(d1) / (spot * iv * math.sqrt(t))


def calculate_gex(df, spot):
    result = df.copy()

    result["gamma"] = result.apply(
        lambda r: option_gamma(
            spot, r["strike"], r["T"], r["iv"]
        ),
        axis=1
    )

    # Conventional call-positive / put-negative assumption.
    sign = np.where(result["type"] == "C", 1.0, -1.0)

    result["gex"] = (
        result["gamma"]
        * result["oi"]
        * result["contract_size"]
        * spot**2
        * 0.01
        * sign
    )

    return result


def find_gamma_flip(df, spot):
    # Recalculate total model GEX over hypothetical BTC prices.
    prices = np.linspace(spot * 0.70, spot * 1.30, 301)
    net_values = []

    for price in prices:
        total = 0.0
        for row in df.itertuples():
            gamma = option_gamma(
                price, row.strike, row.T, row.iv
            )
            sign = 1 if row.type == "C" else -1
            total += (
                gamma * row.oi * row.contract_size
                * price**2 * 0.01 * sign
            )
        net_values.append(total)

    flips = []
    for i in range(1, len(prices)):
        if net_values[i - 1] * net_values[i] < 0:
            x1, x2 = prices[i - 1], prices[i]
            y1, y2 = net_values[i - 1], net_values[i]
            flip = x1 - y1 * (x2 - x1) / (y2 - y1)
            flips.append(flip)

    if not flips:
        return None

    return min(flips, key=lambda x: abs(x - spot))


if st.button("Refresh market data"):
    st.cache_data.clear()

try:
    with st.spinner("Loading Deribit BTC options..."):
        spot, options = get_market_data()
        calculated = calculate_gex(options, spot)

    calls = calculated[calculated["type"] == "C"]
    puts = calculated[calculated["type"] == "P"]

    call_by_strike = calls.groupby("strike")["gex"].sum()
    put_by_strike = puts.groupby("strike")["gex"].sum()
    net_by_strike = calculated.groupby("strike")["gex"].sum()

    call_wall = (
        call_by_strike.idxmax()
        if not call_by_strike.empty else None
    )
    put_wall = (
        put_by_strike.idxmin()
        if not put_by_strike.empty else None
    )

    net_gex = calculated["gex"].sum()
    gamma_flip = find_gamma_flip(options, spot)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("BTC Index Price", f"${spot:,.0f}")
    c2.metric(
        "Call Wall",
        f"${call_wall:,.0f}" if call_wall else "N/A"
    )
    c3.metric(
        "Put Wall",
        f"${put_wall:,.0f}" if put_wall else "N/A"
    )
    c4.metric(
        "Gamma Flip",
        f"${gamma_flip:,.0f}" if gamma_flip else "Not found"
    )

    st.subheader("Net Gamma Exposure")

    st.metric(
        "Net GEX (model units)",
        f"{net_gex:,.2f}",
        help="Estimated exposure proxy using the stated sign and contract assumptions."
    )

    if net_gex > 0:
        st.success("Positive model GEX")
    else:
        st.error("Negative model GEX")

    st.subheader("Gamma Exposure by Strike")

    chart_data = pd.DataFrame({
        "Strike": net_by_strike.index,
        "Net GEX": net_by_strike.values
    }).sort_values("Strike")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=chart_data["Strike"],
        y=chart_data["Net GEX"],
        name="Net GEX"
    ))
    fig.add_vline(
        x=spot,
        line_dash="dash",
        annotation_text="BTC spot"
    )
    if call_wall:
        fig.add_vline(
            x=call_wall,
            line_dash="dot",
            annotation_text="Call wall"
        )
    if put_wall:
        fig.add_vline(
            x=put_wall,
            line_dash="dot",
            annotation_text="Put wall"
        )

    fig.update_layout(
        xaxis_title="BTC Strike ($)",
        yaxis_title="Estimated GEX (model units)",
        height=500,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Options Data")
    display = calculated[
        ["instrument", "strike", "type", "oi", "iv", "gex"]
    ].copy()
    display["iv"] = (display["iv"] * 100).round(2)
    display.columns = [
        "Instrument", "Strike", "Type",
        "Open Interest", "IV (%)", "Model GEX"
    ]
    st.dataframe(display, use_container_width=True)

    st.caption(
        "Data source: Deribit public API. "
        f"Dashboard calculated at {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S UTC}. "
        "Open interest is delayed; this is not a real-time dealer-position feed."
    )

except Exception as error:
    st.error(f"Could not load market data: {error}")
    st.info("Please try refreshing the dashboard later.")
