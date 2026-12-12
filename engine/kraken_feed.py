
import json
import time
import websocket
import pandas as pd
import numpy as np


def fetch_live_trades(
    symbol="BTC/USD",
    max_trades=30,
    timeout=15
):

    records = []
    seen_ids = set()
    connection = None
    error = None

    deadline = time.monotonic() + timeout

    try:

        connection = websocket.create_connection(
            "wss://ws.kraken.com/v2",
            timeout=timeout
        )

        connection.send(json.dumps({
            "method": "subscribe",
            "params": {
                "channel": "trade",
                "symbol": [symbol],
                "snapshot": False
            }
        }))

        while (
            len(records) < max_trades
            and time.monotonic() < deadline
        ):

            connection.settimeout(
                max(0.1, deadline-time.monotonic())
            )

            message = json.loads(connection.recv())

            if message.get("success") is False:
                raise RuntimeError(str(message))

            if message.get("channel") != "trade":
                continue

            for trade in message.get("data", []):

                trade_id = trade.get("trade_id")

                if trade_id is not None:

                    if trade_id in seen_ids:
                        continue

                    seen_ids.add(trade_id)

                price = float(trade["price"])
                quantity = float(trade["qty"])

                timestamp = pd.to_datetime(
                    trade["timestamp"],
                    utc=True
                )

                if not np.isfinite(price) or price <= 0:
                    continue

                if not np.isfinite(quantity) or quantity <= 0:
                    continue

                records.append({
                    "Timestamp_UTC": timestamp,
                    "Asset": trade["symbol"],
                    "Trade_ID": trade_id,
                    "Price_USD": price,
                    "Quantity": quantity,
                    "Side": trade.get("side"),
                    "Data_Source": "Kraken Public WebSocket"
                })

                if len(records) >= max_trades:
                    break

    except Exception as exc:

        error = str(exc)

    finally:

        if connection is not None:
            connection.close()

    data = pd.DataFrame(records)

    if not data.empty:

        data = data.sort_values(
            "Timestamp_UTC",
            kind="stable"
        ).reset_index(drop=True)

    return data, error
