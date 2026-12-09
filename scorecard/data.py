"""Download and parse the two public sources: BCRA's REM survey and BCRA's statistics API."""
import json
import urllib.request
from pathlib import Path

import pandas as pd

REM_URL = ("https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/informes/"
           "relevamiento-expectativas-mercado-historico.xlsx")
API_URL = "https://api.bcra.gob.ar/estadisticas/v4.0/monetarias/{id}?desde=2016-01-01&limit=3000&offset={offset}"
CPI_MONTHLY, FX_WHOLESALE = 27, 5

VARIABLES = {
    "inflation": ("Precios minoristas (IPC nivel general; INDEC)", "var. % mensual"),
    "fx": ("Tipo de cambio nominal", "$/USD"),
}


def _get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "rem-scorecard"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def fetch_series(variable_id):
    rows, offset = [], 0
    while True:
        payload = json.loads(_get(API_URL.format(id=variable_id, offset=offset)))
        page = payload["results"][0]["detalle"]
        rows += page
        offset += len(page)
        if not page or offset >= payload["metadata"]["resultset"]["count"]:
            break
    series = pd.Series({pd.Timestamp(r["fecha"]): r["valor"] for r in rows})
    return series.sort_index()


def download(folder):
    """Save a snapshot of the raw data, so results can be reproduced later."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rem.xlsx").write_bytes(_get(REM_URL))
    fetch_series(CPI_MONTHLY).to_csv(folder / "cpi_monthly.csv", header=["value"], index_label="date")
    fetch_series(FX_WHOLESALE).to_csv(folder / "fx_daily.csv", header=["value"], index_label="date")


def load_forecasts(path, variable):
    """Median forecast by survey month and target month. Annual and 12-month rows are dropped."""
    raw = pd.read_excel(path, sheet_name="Base de Datos Completa", header=1)
    name, unit = VARIABLES[variable]
    rows = raw[(raw["Variable"] == name) & (raw["Referencia"] == unit)]
    # Monthly targets are stored as dates; other horizons are text or bare years.
    rows = rows[rows["Período"].map(lambda v: hasattr(v, "month"))]
    return pd.DataFrame({
        "survey": pd.to_datetime(rows["Fecha de pronóstico"]).dt.to_period("M"),
        "target": pd.to_datetime(rows["Período"]).dt.to_period("M"),
        "forecast": rows["Mediana"].astype(float),
    }).reset_index(drop=True)


def load_actuals(folder, variable):
    """Monthly realised values: CPI month-on-month %, or monthly average wholesale rate."""
    file = "cpi_monthly.csv" if variable == "inflation" else "fx_daily.csv"
    series = pd.read_csv(Path(folder) / file, parse_dates=["date"], index_col="date")["value"]
    if variable == "fx":
        last_day = series.index.max()
        series = series.resample("ME").mean()
        series = series[series.index <= last_day]  # drop the unfinished month
    series.index = series.index.to_period("M")
    return series
