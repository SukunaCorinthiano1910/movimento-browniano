"""Teste da correção de erros de escala nas cotações."""

from __future__ import annotations

import pandas as pd
import pytest

import cotacoes as mp


def test_corrigir_saltos_de_escala_da_fonte():
    datas = pd.bdate_range("2026-01-05", periods=12)
    xpml = [109.9, 110.0, 109.8, 110.1, 1.068, 1.069, 1.064, 109.6, 109.9, 110.2, 110.0, 109.7]
    real = [10.0, 10.5, 9.0, 8.0, 7.5, 7.0, 7.2, 7.4, 7.3, 7.6, 7.8, 8.0]          # queda real de 30%: fica
    p = pd.DataFrame({"XPML11": xpml, "REAL3": real}, index=datas)
    c = mp.corrigir_saltos(p)
    assert c["XPML11"].min() > 100
    assert c["XPML11"].iloc[4] == pytest.approx(110.1)                          # último preço válido
    assert c["REAL3"].tolist() == real
