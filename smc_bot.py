import json
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# FINAL LOCKED PURE SMC SNIPER CONFIG
# (1D -> 1H | CHOCH_DB | ENGULFING | 3-5% SL | 1:3+ RR)
# ==========================================
IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "smc_state.json"
REPORT_FILE = "REPORT.md"
CSV_FILE = "ind_nifty500list.csv"

INITIAL_CAPITAL = 100000.0
RISK_PER_TRADE = 0.01     # 1% risk per trade
MAX_ALLOC = 0.20          # Max 20% capital per stock
MAX_OPEN_SLOTS = 5        # Max 5 open positions
MIN_RR = 3.0
MIN_SL_PCT = 0.03         # Strict 3.0% min SL
MAX_SL_PCT = 0.05         # Strict 5.0% max SL
SL_BUFFER = 0.002         # 0.2% below zone/candle low
TP_BUFFER = 0.003         # 0.3% below Daily swing high
MIN_PRICE = 50.0
MIN_VOL = 100000
CHUNK_SIZE = 25


def now_ist():
    return datetime.now(IST)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "open_positions": [],
        "closed_trades": [],
        "processed_signals": [],
        "last_run_ist": "",
        "scanned_stocks": 0,
    }


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def get_nifty_symbols():
    if not os.path.exists(CSV_FILE):
        try:
            import urllib.request
            req = urllib.request.Request(
                "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            with open(CSV_FILE, "wb") as fp:
                fp.write(data)
        except Exception as e:
            raise FileNotFoundError(
                f"{CSV_FILE} repo ma nathi ane auto-download fail thayu: {e}"
            )

    df = pd.read_csv(CSV_FILE)
    df.columns = [c.strip() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
    sym_col = next(c for c in df.columns if c.lower() == "symbol")
    return [f"{str(s).strip()}.NS" for s in df[sym_col].dropna().unique() if str(s).strip()]


def is_bull(r):
    return r["Close"] > r["Open"]


def is_bear(r):
    return r["Close"] < r["Open"]


def extract_df(batch, sym, n):
    if batch is None or batch.empty:
        return pd.DataFrame()
    try:
        if isinstance(batch.columns, pd.MultiIndex):
            if sym in batch.columns.get_level_values(0):
                df = batch[sym].copy()
            elif sym in batch.columns.get_level_values(1):
                df = batch.xs(sym, axis=1, level=1).copy()
            else:
                return pd.DataFrame()
        else:
            df = batch.copy() if n == 1 else pd.DataFrame()
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in cols):
            return pd.DataFrame()
        df = df[cols].dropna()
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


def filter_completed_1h(df_h, current_ist_naive):
    """Keep strictly closed NSE 1H candles (no repainting on forming candle)."""
    if df_h.empty:
        return df_h
    keep_idx = []
    for ts in df_h.index:
        session_end = ts.replace(hour=15, minute=30, second=0, microsecond=0)
        bar_close = min(ts + timedelta(hours=1), session_end)
        if current_ist_naive >= bar_close + timedelta(minutes=2):
            keep_idx.append(ts)
    return df_h.loc[keep_idx] if keep_idx else pd.DataFrame()


# ==========================================
# DAILY SMC STRUCTURE ENGINE (ONLY CHOCH_DB)
# ==========================================
def get_daily_smc_state(df_d):
    if len(df_d) < 40:
        return None

    rows = df_d.to_dict("records")
    trend = "BULLISH" if rows[10]["Close"] >= rows[0]["Close"] else "BEARISH"
    p1_high = max(r["High"] for r in rows[:10])
    p1_idx = int(np.argmax([r["High"] for r in rows[:10]]))
    p2_low = min(r["Low"] for r in rows[:10])
    p2_idx = int(np.argmin([r["Low"] for r in rows[:10]]))
    p1_low, p2_high, swing_high = p2_low, p1_high, p1_high
    buy_zones = []

    for i in range(10, len(rows)):
        r, rp = rows[i], rows[i - 1]
        if r["High"] > swing_high:
            swing_high = r["High"]

        bear_ret = (is_bear(rp) and is_bear(r) and r["Close"] < rp["Close"]) or (
            is_bull(rp) and is_bear(r) and r["Close"] < rp["Open"]
        )
        bull_ret = (is_bull(rp) and is_bull(r) and r["Close"] > rp["Close"]) or (
            is_bear(rp) and is_bull(r) and r["Close"] > rp["Open"]
        )

        if trend == "BULLISH":
            if bear_ret:
                sh = [rows[k]["High"] for k in range(p2_idx, i + 1)]
                if max(sh) >= p1_high:
                    p1_high = max(sh)
                    p1_idx = p2_idx + int(np.argmax(sh))
                    swing_high = p1_high

            if r["Close"] > p1_high:
                sl = [rows[k]["Low"] for k in range(p1_idx, i + 1)]
                p2_low = min(sl)
                p2_idx = p1_idx + int(np.argmin(sl))
                swing_high = max(swing_high, r["High"])
                p1_high, p1_idx = r["High"], i

            elif rp["Close"] < p2_low and r["Close"] < p2_low:
                trend = "BEARISH"
                p1_low, p1_idx = r["Low"], i
                p2_high, p2_idx = p1_high, i
                buy_zones.clear()
        else:
            if bull_ret:
                sl = [rows[k]["Low"] for k in range(p2_idx, i + 1)]
                if min(sl) <= p1_low:
                    p1_low = min(sl)
                    p1_idx = p2_idx + int(np.argmin(sl))

            if r["Close"] < p1_low:
                sh = [rows[k]["High"] for k in range(p1_idx, i + 1)]
                p2_high = max(sh)
                p2_idx = p1_idx + int(np.argmax(sh))
                p1_low, p1_idx = r["Low"], i

            elif rp["Close"] > p2_high and r["Close"] > p2_high:
                trend = "BULLISH"
                swing_high = max(rp["High"], r["High"])
                seg_db = [rows[k]["Low"] for k in range(p2_idx, i + 1)]
                db_low = min(seg_db)
                db_idx = p2_idx + int(np.argmin(seg_db))

                co_db = rows[db_idx]
                top_db = min(co_db["Open"], co_db["Close"])
                bot_db = co_db["Low"]
                if top_db <= bot_db:
                    top_db, bot_db = max(co_db["Open"], co_db["Close"]), co_db["Low"]
                if top_db > bot_db:
                    buy_zones.append(
                        {"type": "CHOCH_DB", "top": round(top_db, 2), "bottom": round(bot_db, 2), "idx": i}
                    )

                p1_high, p1_idx = swing_high, i
                p2_low, p2_idx = db_low, db_idx

        buy_zones = [z for z in buy_zones if not (r["Close"] < z["bottom"] and i > z["idx"])][-6:]

    return {"trend": trend, "swing_high": round(float(swing_high), 2), "zones": buy_zones}


def is_1h_bullish_engulfing(c1, c2):
    return (
        is_bear(c1)
        and is_bull(c2)
        and c2["Open"] <= c1["Close"] * 1.002
        and c2["Close"] > c1["Open"]
    )


def calc_charges(entry, exit_price, qty, same_day):
    ti, to = entry * qty, exit_price * qty
    if same_day:
        return round(
            min(20.0, ti * 0.0003) + min(20.0, to * 0.0003) + to * 0.00025 + (ti + to) * 0.0001, 2
        )
    return round((ti + to) * 0.00125 + 20.0, 2)


# ==========================================
# MAIN PAPER TRADING ENGINE
# ==========================================
def run_bot():
    run_ts = now_ist()
    run_naive = run_ts.replace(tzinfo=None)
    today_date = run_naive.date()
    in_market_window = (
        run_ts.weekday() < 5
        and ((run_ts.hour == 10 and run_ts.minute >= 15) or (11 <= run_ts.hour <= 15) or (run_ts.hour == 16 and run_ts.minute <= 15))
    )

    state = load_state()
    symbols = get_nifty_symbols()
    open_map = {p["symbol"]: p for p in state["open_positions"]}
    exited_today = {
        t["symbol"]
        for t in state["closed_trades"]
        if str(t.get("exit_time", "")).startswith(str(today_date))
    }

    watchlist = []
    new_signals = []
    scanned = 0

    for s in range(0, len(symbols), CHUNK_SIZE):
        chunk = symbols[s : s + CHUNK_SIZE]
        try:
            bd = yf.download(
                chunk, interval="1d", period="2y", group_by="ticker",
                threads=True, progress=False, auto_adjust=True
            )
            bh = yf.download(
                chunk, interval="1h", period="30d", group_by="ticker",
                threads=True, progress=False, auto_adjust=True
            )
        except Exception:
            time.sleep(2)
            continue

        for sym in chunk:
            clean_sym = sym.replace(".NS", "")
            df_d = extract_df(bd, sym, len(chunk))
            df_h_raw = extract_df(bh, sym, len(chunk))
            if df_d.empty or df_h_raw.empty:
                continue

            df_h = filter_completed_1h(df_h_raw, run_naive)
            if len(df_h) < 3 or len(df_d) < 60:
                continue
            scanned += 1

            latest_ltp = round(float(df_h_raw["Close"].iloc[-1]), 2)

            # 1) UPDATE OPEN POSITIONS (SL / TP CHECK ON NEW COMPLETED 1H BARS)
            if clean_sym in open_map:
                pos = open_map[clean_sym]
                pos["ltp"] = latest_ltp
                pos["unrealized_pnl"] = round((latest_ltp - pos["entry"]) * pos["qty"], 2)

                entry_dt = datetime.fromisoformat(pos["entry_time"])
                after_bars = df_h[df_h.index > entry_dt]
                for bar_ts, bar in after_bars.iterrows():
                    if bar["Low"] <= pos["sl"]:
                        ex_p, status = pos["sl"], "SL"
                    elif bar["High"] >= pos["target"]:
                        ex_p, status = pos["target"], "TP"
                    else:
                        continue

                    same_day = entry_dt.date() == bar_ts.date()
                    gross = round((ex_p - pos["entry"]) * pos["qty"], 2)
                    chg = calc_charges(pos["entry"], ex_p, pos["qty"], same_day)
                    net = round(gross - chg, 2)
                    state["cash"] = round(state["cash"] + pos["cost"] + net, 2)
                    state["closed_trades"].append(
                        {
                            "symbol": clean_sym,
                            "zone": "CHOCH_DB",
                            "entry_time": pos["entry_time"],
                            "exit_time": bar_ts.isoformat(timespec="minutes"),
                            "entry": pos["entry"],
                            "exit_price": ex_p,
                            "sl": pos["sl"],
                            "target": pos["target"],
                            "rr": pos["rr"],
                            "qty": pos["qty"],
                            "status": status,
                            "gross_pnl": gross,
                            "charges": chg,
                            "net_pnl": net,
                        }
                    )
                    state["open_positions"] = [
                        p for p in state["open_positions"] if p["symbol"] != clean_sym
                    ]
                    del open_map[clean_sym]
                    exited_today.add(clean_sym)
                    break
                continue

            # 2) LIQUIDITY FILTER
            if df_d["Close"].tail(20).mean() < MIN_PRICE or df_d["Volume"].tail(20).mean() < MIN_VOL:
                continue

            # 3) DAILY SMC STATE (Strictly previous completed daily bars for zero lookahead)
            last_bar_ts = df_h.index[-1]
            df_d_prev = df_d[df_d.index.date < last_bar_ts.date()]
            st = get_daily_smc_state(df_d_prev)
            if not st or st["trend"] != "BULLISH" or not st["zones"]:
                continue

            # Add near-zone CHOCH_DB stocks to Watchlist (within 4% above zone top)
            latest_zone = st["zones"][-1]
            dist_pct = round((latest_ltp - latest_zone["top"]) / latest_ltp * 100, 2)
            if -2.0 <= dist_pct <= 4.0 and st["swing_high"] > latest_ltp * 1.09:
                watchlist.append(
                    {
                        "symbol": clean_sym,
                        "ltp": latest_ltp,
                        "zone_top": latest_zone["top"],
                        "zone_bot": latest_zone["bottom"],
                        "dist_pct": dist_pct,
                        "swing_high": st["swing_high"],
                    }
                )

            # 4) CHECK ENTRY SIGNAL ON LATEST COMPLETED 1H CANDLE (MARKET HOURS ONLY)
            if not in_market_window or clean_sym in exited_today:
                continue
            if last_bar_ts.date() != today_date:
                continue

            sig_key = f"{clean_sym}_{last_bar_ts.isoformat(timespec='minutes')}"
            if sig_key in state["processed_signals"]:
                continue

            c1 = df_h.iloc[-2].to_dict()
            c2 = df_h.iloc[-1].to_dict()

            mz = next(
                (z for z in reversed(st["zones"]) if c2["Low"] <= z["top"] and c2["Close"] >= z["bottom"]),
                None,
            )
            if not mz or not is_1h_bullish_engulfing(c1, c2):
                continue

            entry = round(float(c2["Close"]), 2)
            tp = round(float(st["swing_high"]) * (1 - TP_BUFFER), 2)
            sl = round(min(float(mz["bottom"]), float(c2["Low"])) * (1 - SL_BUFFER), 2)
            risk, rew = entry - sl, tp - entry
            if risk <= 0 or rew <= 0:
                continue
            sl_pct = risk / entry
            if not (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT):
                continue
            rr = round(rew / risk, 2)
            if rr < MIN_RR:
                continue

            new_signals.append(
                {
                    "sig_key": sig_key,
                    "symbol": clean_sym,
                    "entry_time": last_bar_ts.isoformat(timespec="minutes"),
                    "entry": entry,
                    "sl": sl,
                    "target": tp,
                    "sl_pct": round(sl_pct * 100, 2),
                    "rr": rr,
                    "zone_top": mz["top"],
                    "zone_bot": mz["bottom"],
                }
            )
        time.sleep(0.6)

    # 5) EXECUTE QUALIFIED SIGNALS (SORTED BY HIGHEST RR, MAX 5 SLOTS)
    new_signals.sort(key=lambda x: x["rr"], reverse=True)
    for sig in new_signals:
        state["processed_signals"].append(sig["sig_key"])
        if len(state["open_positions"]) >= MAX_OPEN_SLOTS:
            continue
        if any(p["symbol"] == sig["symbol"] for p in state["open_positions"]):
            continue

        invested = sum(p["cost"] for p in state["open_positions"])
        equity = state["cash"] + invested
        risk_ps = sig["entry"] - sig["sl"]
        qty = min(
            int((equity * RISK_PER_TRADE) // risk_ps),
            int((equity * MAX_ALLOC) // sig["entry"]),
            int(state["cash"] // sig["entry"]),
        )
        if qty < 1:
            continue

        cost = round(qty * sig["entry"], 2)
        state["cash"] = round(state["cash"] - cost, 2)
        state["open_positions"].append(
            {
                "symbol": sig["symbol"],
                "zone": "CHOCH_DB",
                "entry_time": sig["entry_time"],
                "entry": sig["entry"],
                "ltp": sig["entry"],
                "sl": sig["sl"],
                "target": sig["target"],
                "sl_pct": sig["sl_pct"],
                "rr": sig["rr"],
                "qty": qty,
                "cost": cost,
                "unrealized_pnl": 0.0,
            }
        )

    state["processed_signals"] = state["processed_signals"][-300:]
    state["last_run_ist"] = run_ts.strftime("%Y-%m-%d %I:%M %p IST")
    state["scanned_stocks"] = scanned
    save_state(state)
    write_report(state, watchlist, in_market_window)
    print(f"Done! Scanned {scanned} stocks | Open: {len(state['open_positions'])} | Watchlist: {len(watchlist)}")


def write_report(state, watchlist, in_market_window):
    open_pos = state["open_positions"]
    closed = state["closed_trades"]

    invested = sum(p["cost"] for p in open_pos)
    unrealized = sum(p.get("unrealized_pnl", 0.0) for p in open_pos)
    realized = sum(t["net_pnl"] for t in closed)
    total_equity = state["cash"] + invested + unrealized
    roi = (total_equity - state["initial_capital"]) / state["initial_capital"] * 100

    wins = [t for t in closed if t["net_pnl"] > 0]
    losses = [t for t in closed if t["net_pnl"] <= 0]
    wr = (len(wins) / len(closed) * 100) if closed else 0.0
    gp = sum(t["net_pnl"] for t in wins)
    gl = abs(sum(t["net_pnl"] for t in losses))
    pf = f"{gp / gl:.2f}" if gl > 0 else ("INF" if gp > 0 else "0.00")

    lines = [
        "# Pure SMC Sniper Paper Bot (`1D -> 1H`)",
        f"**Last Updated:** {state['last_run_ist']} | **Mode:** {'LIVE SCAN' if in_market_window else 'OFF-HOURS (Monitoring)'}",
        f"**Rules:** Nifty 500 | Only `CHOCH_DB` | `1H Bullish Engulfing` | `SL 3%-5%` | `Min 1:3 RR` | `Scanned: {state['scanned_stocks']} stocks`",
        "",
        "## Portfolio Summary",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Initial Capital | ₹{state['initial_capital']:,.0f} |",
        f"| Available Cash | ₹{state['cash']:,.0f} |",
        f"| Invested Value | ₹{invested:,.0f} |",
        f"| Unrealized P&L | ₹{unrealized:+,.0f} |",
        f"| Realized Net P&L (After Charges) | ₹{realized:+,.0f} |",
        f"| **Total Equity** | **₹{total_equity:,.0f} ({roi:+.2f}%)** |",
        f"| Open Slots Used | {len(open_pos)} / {MAX_OPEN_SLOTS} |",
        f"| Closed Trades (W/L) | {len(closed)} ({len(wins)}W / {len(losses)}L) |",
        f"| Win Rate / Net PF | {wr:.1f}% / {pf} |",
        "",
        "## Active Open Positions",
    ]

    if not open_pos:
        lines.append("_No open positions right now. Waiting for A+ `CHOCH_DB` + `1H Engulfing` setup._")
    else:
        lines += [
            "| Symbol | Entry Date | Entry | LTP | SL (SL%) | Target | RR | Qty | Unrl P&L |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for p in open_pos:
            lines.append(
                f"| **{p['symbol']}** | {p['entry_time']} | ₹{p['entry']} | ₹{p['ltp']} | "
                f"₹{p['sl']} ({p['sl_pct']}%) | ₹{p['target']} | 1:{p['rr']} | {p['qty']} | ₹{p['unrealized_pnl']:+,.0f} |"
            )

    lines += ["", "## Active `CHOCH_DB` Watchlist (Near Buying Zone)"]
    watchlist.sort(key=lambda x: abs(x["dist_pct"]))
    if not watchlist:
        lines.append("_No Nifty 500 stocks currently within 4% of a fresh Daily `CHOCH_DB` zone._")
    else:
        lines += [
            "| Symbol | LTP | DB Zone (Bot - Top) | Distance | Daily Swing High |",
            "| :--- | ---: | :---: | ---: | ---: |",
        ]
        for w in watchlist[:15]:
            lines.append(
                f"| **{w['symbol']}** | ₹{w['ltp']} | ₹{w['zone_bot']} - ₹{w['zone_top']} | {w['dist_pct']:+.1f}% | ₹{w['swing_high']} |"
            )

    lines += ["", "## Closed Trades History"]
    if not closed:
        lines.append("_No closed trades yet._")
    else:
        lines += [
            "| Symbol | Entry -> Exit | Status | Entry | Exit | Qty | Net P&L |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
        for t in reversed(closed[-30:]):
            lines.append(
                f"| **{t['symbol']}** | {t['entry_time'][:10]} -> {t['exit_time'][:10]} | **{t['status']}** | "
                f"₹{t['entry']} | ₹{t['exit_price']} | {t['qty']} | ₹{t['net_pnl']:+,.0f} |"
            )

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_bot()
