"""Preços de Bitcoin, Ethereum e Solana e câmbio USD/BRL pelo Yahoo Finance."""

from __future__ import annotations

import pandas as pd

ATIVOS = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "Ibovespa": "^BVSP",
    "Nasdaq": "^IXIC",
}
CAMBIO = "USDBRL=X"
CRIPTOS = ["Bitcoin", "Ethereum", "Solana"]


def baixar_precos(periodo: str = "1y") -> pd.DataFrame:
    """Fechamentos diários (sem ajuste) dos 5 ativos e do câmbio, colunas com os nomes de ATIVOS e 'USDBRL'."""
    import warnings
    import yfinance as yf
    simbolos = list(ATIVOS.values()) + [CAMBIO]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dados = yf.download(simbolos, period=periodo, auto_adjust=False, progress=False, threads=True)
    if dados is None or dados.empty:
        return pd.DataFrame()
    fech = dados["Close"]
    nomes = {v: k for k, v in ATIVOS.items()}
    nomes[CAMBIO] = "USDBRL"
    fech = fech.rename(columns=nomes)
    fech.index = pd.to_datetime(fech.index).tz_localize(None).normalize()
    return fech.groupby(level=0).last()
