"""Rules-based total-return stock index.

Index rules implemented here
----------------------------
* universe: ``Stock_A`` .. ``Stock_J``.
* On the first business day of every month the index holds the three
  largest constituents by market capitalisation, ranked on the close of
  the last business day of the immediately preceding month.
* weights: 50% to the largest, 25% each to the second and third.
* The selection becomes effective *close of business* on the first
  business day of the month.  The index therefore still runs on the
  previous month's portfolio during that day, and the new portfolio
  drives returns from that close onwards.
* Base level 100; business days are Monday to Friday, no holidays.

Because every company has the same number of shares outstanding, ranking
by market capitalisation is equivalent to ranking by price, and the level
can be carried forward with a constant share count between rebalances
(which lets weights drift intra-month, as an index without daily
rebalancing should).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

# ``index_model/index.py`` -> repo root -> ``data_sources/stock_prices.csv``
data = Path(__file__).resolve().parents[1] / "data_sources" / "stock_prices.csv"

universe = [f"Stock_{letter}" for letter in "ABCDEFGHIJ"]
weights = (0.50, 0.25, 0.25)
starting_level = 100.0
date_format = "%d/%m/%Y"


class IndexModel:
    """Calculates and exports levels for the index described above."""
    def __init__(self) -> None:
        prices = pd.read_csv(data)

        prices["Date"] = pd.to_datetime(prices["Date"], format=date_format)
        prices = prices.set_index("Date")[universe].sort_index()
        prices = prices[prices.index.dayofweek < 5]  # business days are Mon-Fri

        self.prices = prices.astype(float)
        self._index_levels: pd.Series | None = None

    @property
    def index_levels(self) -> pd.Series:
        if self._index_levels is None:
            raise RuntimeError("Call calc_index_level() before accessing index_levels.")
        return self._index_levels

    def calc_index_level(self, start_date: dt.date, end_date: dt.date) -> None:
        """Calculate index levels for every business day in the window."""
        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        if start > end:
            raise ValueError(f"start_date {start_date} is after end_date {end_date}.")

        calendar = self.prices.index[(self.prices.index >= start) & (self.prices.index <= end)]

        # Selection takes effect on the first business day of each month.
        effective_dates = set(
            pd.Series(calendar, index=calendar).groupby([calendar.year, calendar.month]).min()
        )

        level = starting_level
        shares = pd.Series(dtype=float)
        levels: dict[pd.Timestamp, float] = {}

        for i, date in enumerate(calendar):
            if i > 0:
                # Constant share count since the last rebalance.
                level = float(self.prices.loc[date, shares.index].dot(shares))
            levels[date] = level

            if date in effective_dates:
                # Rank on the last business day of the preceding month.
                prior_dates = self.prices.index[self.prices.index < date.replace(day=1)]
                if prior_dates.empty:
                    raise ValueError(
                        f"No price history before {date.replace(day=1).date()} to rank "
                        f"the selection effective {date.date()}. The price file must "
                        "cover the last business day of the preceding month."
                    )
                # Identical shares outstanding, so market cap ranks as price does.
                # ``mergesort`` is stable, so ties break on the universe's declared
                # order — reruns are deterministic.
                ranked = self.prices.loc[prior_dates[-1]].sort_values(
                    ascending=False, kind="mergesort"
                )
                constituents = ranked.index[: len(weights)]

                # Set on this close, so it only moves the level from the next
                # business day onwards.
                weight_series = pd.Series(weights, index=constituents)
                shares = weight_series * level / self.prices.loc[date, constituents]

        index_levels = pd.Series(levels, name="index_level").sort_index()
        index_levels.index.name = "Date"
        self._index_levels = index_levels

    def export_values(self, file_name: str) -> None:
        """Write the calculated levels to CSV at full precision."""
        output = self.index_levels.reset_index()
        output["Date"] = output["Date"].dt.strftime(date_format)
        Path(file_name).parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(file_name, index=False)
