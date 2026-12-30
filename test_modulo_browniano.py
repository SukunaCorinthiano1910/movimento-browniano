"""Testes do movimento browniano (GBM e Vasicek) com dados simulados, sem internet."""
import io

import numpy as np
import pandas as pd
import pytest

import modulo_browniano as mb


def _gbm(mu=0.10, sigma=0.25, n=5000, s0=100.0, semente=1):
    dt = 1 / 252
    z = np.random.default_rng(semente).standard_normal(n)
    lr = (mu - sigma ** 2 / 2) * dt + sigma * np.sqrt(dt) * z
    return pd.Series(s0 * np.exp(np.cumsum(lr)), index=pd.bdate_range("2010-01-01", periods=n))


def _vasicek(kappa=2.0, theta=10.0, sigma=1.5, r0=14.0, n=4000, semente=2):
    par = {"kappa": kappa, "theta": theta, "sigma": sigma, "r0": r0, "periodos_ano": 252}
    caminho = mb.simular_vasicek(par, n, n_sim=1, semente=semente)[0]
    return pd.Series(caminho, index=pd.bdate_range("2010-01-01", periods=n + 1))


def test_gbm_recupera_sigma_e_mu():
    par = mb.estimar_gbm(_gbm())
    assert par["sigma"] == pytest.approx(0.25, abs=0.01)
    assert par["mu"] == pytest.approx(0.10, abs=0.08)        # μ é estimado com muito mais erro que σ
    assert par["p_jarque_bera"] > 0.01 and par["p_ar1"] > 0.01   # dados gerados por um GBM passam nos testes


def test_quantis_e_probabilidade_do_gbm():
    par = {"s0": 100.0, "mu": 0.0, "sigma": 0.3, "periodos_ano": 252, "data": pd.Timestamp("2026-10-30")}
    q = mb.quantis_gbm(par, 252, usar_tendencia=False)
    assert q.loc[0, "p50"] == pytest.approx(100)
    assert q.loc[252, "p50"] == pytest.approx(100 * np.exp(-0.3 ** 2 / 2))
    assert q.loc[252, "esperado"] == pytest.approx(100)
    assert mb.probabilidade_acima(par, q.loc[252, "p50"], 252, False) == pytest.approx(0.5)
    assert mb.probabilidade_acima(par, q.loc[252, "p95"], 252, False) == pytest.approx(0.05)
    caminhos = mb.simular_gbm(par, 252, n_sim=20000, usar_tendencia=False)
    assert np.mean(caminhos[:, -1]) == pytest.approx(100, rel=0.02)          # E[S_T] = S₀ com μ = 0
    assert np.median(caminhos[:, -1]) == pytest.approx(q.loc[252, "p50"], rel=0.02)


def test_vasicek_recupera_parametros_e_reversao():
    par = mb.estimar_vasicek(_vasicek())
    assert par["theta"] == pytest.approx(10.0, abs=0.8)
    assert par["kappa"] == pytest.approx(2.0, abs=0.8)
    assert par["sigma"] == pytest.approx(1.5, abs=0.15)
    assert par["p_reversao"] < 0.05
    q = mb.quantis_vasicek(par, 2520)
    assert q.loc[2520, "esperado"] == pytest.approx(par["theta"], abs=0.01)   # converge para θ
    assert (q["p05"] <= q["p95"]).all()


def test_curva_prefixada_interpola_no_prazo_fixo():
    csv = ("Tipo Titulo;Data Vencimento;Data Base;Taxa Compra Manha;Taxa Venda Manha;PU Compra Manha;PU Venda Manha;PU Base Manha\n"
           "Tesouro Prefixado;30/10/2027;30/10/2026;14,00;14,10;1;1;1\n"
           "Tesouro Prefixado;30/10/2029;30/10/2026;15,00;15,10;1;1;1\n"
           "Tesouro Selic;01/03/2029;30/10/2026;0,06;0,07;1;1;1\n")
    pref = mb.ler_precos_taxas_tesouro(csv.encode("latin-1"))
    assert set(pref["Tipo Titulo"]) == {"Tesouro Prefixado"}
    s = mb.taxa_prazo_constante(pref, 2)
    # 2 anos fica entre 1 ano (14%) e 3 anos (15%): interpolação linear pelos dias corridos
    assert s.iloc[0] == pytest.approx(14.0 + (2 * 365.25 - 365) / (1096 - 365), abs=0.01)
