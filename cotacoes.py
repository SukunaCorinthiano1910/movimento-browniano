"""Fechamentos diários de ações, ETFs e FIIs da B3 pelo Yahoo Finance."""

from __future__ import annotations

import pandas as pd


def baixar_fechamentos(ativos: list, periodo: str = "1y", incluir_ibovespa: bool = False,
                       ajustado: bool = False) -> pd.DataFrame:
    """Fechamentos diários, colunas sem .SA. Sem ajuste por proventos (como mostram as corretoras) ou,
    com `ajustado`, ajustados por proventos (para retornos de longo prazo, como no Markowitz).
    Com `incluir_ibovespa`, acrescenta a coluna IBOVESPA (^BVSP)."""
    import warnings
    import yfinance as yf
    simbolos = [f"{a}.SA" for a in ativos] + (["^BVSP"] if incluir_ibovespa else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dados = yf.download(simbolos, period=periodo, auto_adjust=False, progress=False, threads=True)
    if dados is None or dados.empty:
        return pd.DataFrame()
    fech = dados["Adj Close" if ajustado and "Adj Close" in dados else "Close"]
    if isinstance(fech, pd.Series):
        fech = fech.to_frame(simbolos[0])
    fech.columns = ["IBOVESPA" if str(c) == "^BVSP" else str(c).replace(".SA", "") for c in fech.columns]
    fech.index = pd.to_datetime(fech.index).tz_localize(None)
    return corrigir_saltos(fech.dropna(how="all"))


def corrigir_saltos(precos: pd.DataFrame, fator: float = 3.0, janela: int = 11) -> pd.DataFrame:
    """Corrige erros de escala da fonte (ex.: XPML11 cotado a R$ 1,07 em vez de R$ 110 por 3 dias no Yahoo).

    Um preço mais de `fator` vezes acima ou abaixo da mediana dos dias vizinhos é tratado como erro de dado e
    trocado pelo último preço válido. Quedas e altas reais de ações, ETFs e FIIs ficam bem abaixo de 3× em
    relação à mediana de ±5 pregões, então não são afetadas."""
    mediana = precos.rolling(janela, center=True, min_periods=3).median()
    razao = precos / mediana
    erro = (razao > fator) | (razao < 1 / fator)
    if not erro.any().any():
        return precos
    return precos.mask(erro).ffill().where(precos.notna())
