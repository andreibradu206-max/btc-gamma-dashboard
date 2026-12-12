
import math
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
st.caption("Deribit BTC options | Open-interest-based gamma model")

st.warning(
    "Important: Open interest is delayed by 8 hours. "
    "Public data does not reveal dealer positions. "
    "Gamma exposure is estimated using an explicit positioning assumption, "
    "not verified dealer inventory."
)

sign_choice = st.sidebar.radio(
    "Positioning assumption",
    [
        "Calls positive / Puts negative",
        "Calls negative / Puts positive"
    ]
)

call_sign = 1.0 if sign_choice.startswith("Calls positive") else -1.0
put_sign = -call_sign

st.sidebar.caption(
    "This assumption changes Net GEX and Gamma Flip. "
    "Neither choice is confirmed dealer positioning."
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
        raise RuntimeError(
            data["error"].get("message", "Deribit API error")
        )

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
        {
            "currency": "BTC",
            "kind": "option",
            "expired": "false"
        }
    )

    summaries = api_call(
        "get_book_summary_by_currency",
        {
            "currency": "BTC",
            "kind": "option"
        }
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

        if not meta:
            continue

        oi = item.get("open_interest")
        iv_percent = item.get("mark_iv")

        if oi is None or iv_percent is None:
            continue

        oi = float(oi)
        iv = float(iv_percent) / 100.0

        if oi <= 0 or iv <= 0:
            continue

        # Use Deribit's official instrument metadata.
        # Do not calculate expiry from the instrument name.
        expiry_ms = meta.get("expiration_timestamp")

        if not expiry_ms:
            continue

        expiry = datetime.fromtimestamp(
            float(expiry_ms) / 1000.0,
            tz=timezone.utc
        )

        seconds = (expiry - now).total_seconds()

        if seconds <= 0:
            continue

        strike = meta.get("strike")
        option_type = str(
            meta.get("option_type", "")
        ).lower()

        if option_type not in ("call", "put"):
            continue

        if strike is None or float(strike) <= 0:
            continue

        rows.append({
            "instrument": name,
            "expiry": expiry,
            "strike": float(strike),
            "type": "C" if option_type == "call" else "P",
            "oi": oi,
            "iv": iv,
            "T": seconds / (365.25 * 24 * 3600)
        })

    if not rows:
        raise RuntimeError(
            "No usable BTC options data returned."
        )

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


def calculate_gex(df, spot, call_sign, put_sign):
    result = df.copy()

    result["gamma"] = result.apply(
        lambda r: option_gamma(
            spot,
            r["strike"],
            r["T"],
            r["iv"]
        ),
        axis=1
    )

    result["sign"] = np.where(
        result["type"] == "C",
        call_sign,
        put_sign
    )

    # Deribit option open interest is already expressed
    # in the underlying coin (BTC). Do not multiply by
    # contract_size again.
    #
    # This is an estimated USD exposure proxy for a 1% move.
    result["gex"] = (
        result["gamma"]
        * result["oi"]
        * spot ** 2
        * 0.01
        * result["sign"]
    )

    return result


def find_gamma_flip(df, spot, call_sign, put_sign):
    prices = np.linspace(
        spot * 0.70,
        spot * 1.30,
        601
    )

    flips = []

    for price in prices:
        total = 0.0

        for row in df.itertuples():
            gamma = option_gamma(
                price,
                row.strike,
                row.T,
                row.iv
            )

            sign = call_sign if row.type == "C" else put_sign

            total += (
                gamma
                * row.oi
                * price ** 2
                * 0.01
                * sign
            )

        flips.append(total)

    crossings = []

    for i in range(1, len(prices)):
        if flips[i - 1] * flips[i] < 0:
            x1, x2 = prices[i - 1], prices[i]
            y1, y2 = flips[i - 1], flips[i]

            crossing = x1 - y1 * (x2 - x1) / (y2 - y1)
            crossings.append(crossing)

    if not crossings:
        return None

    return min(crossings, key=lambda x: abs(x - spot))


if st.button("Refresh market data"):
    st.cache_data.clear()
try:
    with st.spinner("Loading Deribit BTC options..."):
        spot, options = get_market_data()

        expiry_dates = sorted(
            options["expiry"].dt.strftime("%d %b %Y").unique()
        )

        expiry_choices = ["All expiries"] + expiry_dates

        selected_expiry = st.selectbox(
            "Select Options Expiry",
            expiry_choices
        )

        if selected_expiry != "All expiries":
            options = options[
                options["expiry"].dt.strftime("%d %b %Y")
                == selected_expiry
            ].copy()

        calculated = calculate_gex(
            options,
            spot,
            call_sign,
            put_sign
        )

    calls = calculated[
        calculated["type"] == "C"
    ]

    puts = calculated[
        calculated["type"] == "P"
    ]

    call_by_strike = calls.groupby("strike")["gex"].sum()
    put_by_strike = puts.groupby("strike")["gex"].sum()

    net_by_strike = calculated.groupby("strike")["gex"].sum()

    # Walls are the strikes with the largest absolute
    # exposure for each option type.
    call_wall = (
        call_by_strike.abs().idxmax()
        if not call_by_strike.empty else None
    )

    put_wall = (
        put_by_strike.abs().idxmax()
        if not put_by_strike.empty else None
    )

    net_gex = calculated["gex"].sum()

    gamma_flip = find_gamma_flip(
        options,
        spot,
        call_sign,
        put_sign
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("BTC Index Price", f"${spot:,.0f}")

    c2.metric(
        "Call Wall",
        f"${call_wall:,.0f}" if call_wall is not None else "N/A"
    )

    c3.metric(
        "Put Wall",
        f"${put_wall:,.0f}" if put_wall is not None else "N/A"
    )

    c4.metric(
        "Gamma Flip",
        f"${gamma_flip:,.0f}"
        if gamma_flip is not None else "Not found"
    )

    st.subheader("Net Gamma Exposure")

    st.metric(
        "Net GEX (estimated USD per 1% move)",
        f"${net_gex:,.2f}"
    )

    if net_gex > 0:
        st.success("Positive model GEX")
    elif net_gex < 0:
        st.error("Negative model GEX")
    else:
        st.info("Net model GEX is approximately zero")

    st.caption(
        "This is a model estimate, not confirmed dealer exposure. "
        "Black-Scholes gamma is calculated using mark IV, "
        "with a zero interest-rate assumption."
    )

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

    if call_wall is not None:
        fig.add_vline(
            x=call_wall,
            line_dash="dot",
            annotation_text="Call wall"
        )

    if put_wall is not None:
        fig.add_vline(
            x=put_wall,
            line_dash="dot",
            annotation_text="Put wall"
        )

    fig.update_layout(
        xaxis_title="BTC Strike ($)",
        yaxis_title="Estimated GEX (USD per 1% move)",
        height=500,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Options Data")

    display = calculated[
        ["instrument", "expiry", "strike", "type", "oi", "iv", "gamma", "gex"]
    ].copy()

    display["iv"] = (display["iv"] * 100).round(2)
    display["gamma"] = display["gamma"].round(8)
    display["gex"] = display["gex"].round(2)

    display.columns = [
        "Instrument",
        "Expiry (UTC)",
        "Strike",
        "Type",
        "Open Interest (BTC)",
        "IV (%)",
        "BS Gamma",
        "Model GEX"
    ]

    st.dataframe(
        display,
        use_container_width=True
    )

    st.caption(
        "Data source: Deribit public API. "
        f"Dashboard calculated at "
        f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S UTC}. "
        "Open interest is delayed by 8 hours. "
        "Dealer positioning is not publicly observable."
    )

except Exception as error:
    st.error(f"Could not load market data: {error}")
    st.info("Please try refreshing the dashboard later.")
