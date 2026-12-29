import pandas as pd
import requests
import sys
from bs4 import BeautifulSoup
import logging
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from import_utils import ensure_datasets_dir, save_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Offline compatibility.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

MONTHS = {name: month for month, name in enumerate(
    ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"), start=1
)}


class BrazilCanolaPriceExtractor:
    """Extracts monthly canola prices from Agrolink (RS state and national averages)."""

    def __init__(self):
        self.url = "https://www.agrolink.com.br/cotacoes/historico/rs/canola-comum-sc-60sc"
        self.output_filename = "BR_CANOLA_PRICES.csv"
        self.datasets_dir = ensure_datasets_dir()

        # Session with retry
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7',
        }

    def fetch_data(self) -> pd.DataFrame:
        """Fetch and parse the canola price table from Agrolink."""
        logger.info(f"Fetching canola prices from {self.url}")
        response = self.session.get(self.url, headers=self.headers, timeout=30)
        response.raise_for_status()

        return self.parse_history_table(response.content)

    @classmethod
    def parse_history_table(cls, content: bytes) -> pd.DataFrame:
        soup = BeautifulSoup(content, 'html.parser')
        # The page now puts a year-by-month summary before the detailed table.
        # Only detailed rows have a month and year followed by two price cells.
        for table in soup.find_all('table'):
            rows = []
            for tr in table.select('tbody tr'):
                cells = [cell.get_text(' ', strip=True) for cell in tr.find_all(['th', 'td'])]
                if len(cells) >= 3 and pd.notna(cls._parse_month_year(cells[0])):
                    rows.append(cells[:3])
            if rows:
                return pd.DataFrame(rows, columns=['Month_Year', 'State_Price', 'National_Price'])
        raise ValueError("Agrolink's detailed monthly canola price table is missing or empty")

    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and transform the raw scraped data."""
        df = df.copy()

        # Parse date: format is "M/YYYY" (e.g., "3/2026")
        df['Date'] = df['Month_Year'].apply(self._parse_month_year)
        df = df.dropna(subset=['Date'])

        # Parse prices: Brazilian format with comma as decimal separator
        df['State_Price'] = df['State_Price'].apply(self._parse_price)
        df['National_Price'] = df['National_Price'].apply(self._parse_price)
        df = df.dropna(subset=['State_Price', 'National_Price'], how='all')
        if df.empty:
            raise ValueError("Agrolink supplied no valid monthly canola prices")

        # Keep only relevant columns and sort
        df = df[['Date', 'State_Price', 'National_Price']]
        df = df.sort_values('Date').reset_index(drop=True)

        logger.info(f"Processed data: {len(df)} rows, {df['Date'].min()} to {df['Date'].max()}")
        return df

    @staticmethod
    def _parse_month_year(value: str) -> pd.Timestamp:
        """Parse numeric or Portuguese abbreviated months."""
        try:
            parts = value.strip().split('/')
            if len(parts) == 2:
                month_text, year_text = (part.strip() for part in parts)
                month = int(month_text) if month_text.isdecimal() else MONTHS[month_text.casefold().rstrip('.')]
                year = int(year_text)
                return pd.Timestamp(year=year, month=month, day=1)
        except (ValueError, KeyError):
            pass
        return pd.NaT

    @staticmethod
    def _parse_price(value: str) -> float:
        """Parse Brazilian price format (e.g., '128,2040') to float."""
        try:
            return float(value.strip().removeprefix('R$').strip().replace('.', '').replace(',', '.'))
        except (ValueError, AttributeError):
            return float('nan')

    def save_data(self, df: pd.DataFrame) -> None:
        """Save processed data to CSV."""
        output_path = save_dataset(df, self.output_filename, index=False)
        logger.info(f"Data saved to {output_path}")

    def merge_history(self, df: pd.DataFrame) -> pd.DataFrame:
        path = self.datasets_dir / self.output_filename
        if not path.is_file():
            return df
        existing = pd.read_csv(path, parse_dates=['Date']).set_index('Date')
        current = df.set_index('Date')
        # The new page shows two decimal places. Keep previously published
        # precision when the new displayed value rounds to the same price.
        previous = existing.reindex(current.index)
        current = current.mask(current.eq(current.round(2)) & current.eq(previous.round(2)), previous)
        # The detail table exposes only its latest page of observations.
        return current.combine_first(existing).sort_index().reset_index()

    def run(self):
        """Main execution method."""
        with track_run("br_canola_prices") as stats:
            logger.info("Starting Brazil Canola Price extraction from Agrolink")
            raw_data = self.fetch_data()
            df = self.merge_history(self.process_data(raw_data))
            self.save_data(df)

            # Compatibility conversion: two metrics (State_Price, National_Price) with dims.metric
            long = (
                df.melt(id_vars=["Date"], value_vars=["State_Price", "National_Price"],
                        var_name="metric", value_name="value")
                  .dropna(subset=["value"])
                  .assign(
                      date=lambda d: pd.to_datetime(d["Date"]).dt.date,
                      dims=lambda d: d["metric"].map(lambda m: {"metric": m}),
                  )
                  [["date", "value", "dims"]]
            )
            result = record_series(long, series_id="BR_CANOLA_PRICES",
                                   run_id=stats["run_id"])
            stats["rows_written"] += result.rows_written
            stats["rows_added"]   += result.rows_added
            stats["rows_revised"] += result.rows_revised
            logger.info("Brazil Canola Price extraction completed successfully")


def run():
    BrazilCanolaPriceExtractor().run()


if __name__ == "__main__":
    run()
