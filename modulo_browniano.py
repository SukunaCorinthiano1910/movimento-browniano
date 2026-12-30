"""Movimento browniano para projetar o comportamento de ações, ETFs, FIIs, criptomoedas e juros futuros.

Preços — movimento browniano geométrico (GBM), o modelo de Black-Scholes-Merton:
    dS = μ·S·dt + σ·S·dW   ⇒   S_T = S₀·exp((μ − σ²/2)·T + σ·W_T),   W_T ~ N(0, T)
    log-retornos ~ N((μ − σ²/2)·Δt, σ²·Δt); E[S_T] = S₀·e^{μT}; mediana = S₀·e^{(μ − σ²/2)T}.
    Estimação: σ² = Var(log-retornos)·m e μ = média(log-retornos)·m + σ²/2 (m = pregões ou dias por ano).

Juros — o GBM não serve (taxas não crescem sem limite e voltam a níveis médios). Usa-se o browniano com
reversão à média de Vasicek (processo de Ornstein-Uhlenbeck):
    dr = κ·(θ − r)·dt + σ·dW
    E[r_T] = θ + (r₀ − θ)·e^{−κT};  Var[r_T] = σ²/(2κ)·(1 − e^{−2κT});  meia-vida = ln 2 / κ.
    Estimação exata pela regressão AR(1) diária rₜ₊₁ = a + b·rₜ + eₜ: κ = −ln(b)·m, θ = a/(1 − b),
    σ = sd(e)·√(2κ / (1 − b²)).

Juros futuros: taxas prefixadas do Tesouro Direto (Tesouro Prefixado/LTN e com juros semestrais/NTN-F),
interpoladas linearmente em prazos fixos (1, 2 e 3 anos), como aproximação da curva de DI futuro da B3,
que não tem fonte pública gratuita.

Validação (p-valores): Jarque-Bera (H₀: log-retornos normais, hipótese do GBM) e AR(1) dos retornos
(H₀: φ = 0, incrementos independentes do browniano).
"""
from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

URL_TESOURO_PRECO_TAXA = ("https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3/"
                          "resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/precotaxatesourodireto.csv")
PREFIXADOS = ("Tesouro Prefixado", "Tesouro Prefixado com Juros Semestrais")
QUANTIS = {"p05": 0.05, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p95": 0.95}


# ──────────────────────────────────────────────
# Preços: movimento browniano geométrico
# ──────────────────────────────────────────────

def estimar_gbm(precos: pd.Series, periodos_ano: int = 252) -> dict:
    """μ e σ anuais do GBM, com os testes de normalidade (Jarque-Bera) e de independência (AR(1))."""
    precos = precos.dropna().astype(float)
    lr = np.log(precos).diff().dropna().values
    if len(lr) < 30:
        raise ValueError("Histórico insuficiente para estimar o movimento browniano (mínimo de 30 retornos).")
    sigma = float(np.std(lr, ddof=1) * np.sqrt(periodos_ano))
    mu = float(np.mean(lr) * periodos_ano + sigma ** 2 / 2)
    jb = stats.jarque_bera(lr)
    ar = stats.linregress(lr[:-1], lr[1:])
    return {"s0": float(precos.iloc[-1]), "data": precos.index[-1], "mu": mu, "sigma": sigma,
            "periodos_ano": periodos_ano, "n": len(lr), "curtose": float(stats.kurtosis(lr)),
            "assimetria": float(stats.skew(lr)), "p_jarque_bera": float(jb.pvalue),
            "phi": float(ar.slope), "p_ar1": float(ar.pvalue)}


def quantis_gbm(par: dict, dias: int, usar_tendencia: bool = True) -> pd.DataFrame:
    """Quantis analíticos (lognormal) e valor esperado do preço para 1..dias à frente."""
    mu = par["mu"] if usar_tendencia else 0.0
    t = np.arange(0, dias + 1) / par["periodos_ano"]
    centro = np.log(par["s0"]) + (mu - par["sigma"] ** 2 / 2) * t
    dp = par["sigma"] * np.sqrt(t)
    saida = {nome: np.exp(centro + stats.norm.ppf(q) * dp) for nome, q in QUANTIS.items()}
    saida["esperado"] = par["s0"] * np.exp(mu * t)
    return pd.DataFrame(saida, index=pd.RangeIndex(0, dias + 1, name="passo"))


def simular_gbm(par: dict, dias: int, n_sim: int = 2000, usar_tendencia: bool = True, semente: int = 7) -> np.ndarray:
    """Trajetórias: Sₜ₊Δ = Sₜ·exp((μ − σ²/2)Δt + σ√Δt·Z). Matriz n_sim × (dias + 1)."""
    mu = par["mu"] if usar_tendencia else 0.0
    dt = 1 / par["periodos_ano"]
    z = np.random.default_rng(semente).standard_normal((n_sim, dias))
    incrementos = (mu - par["sigma"] ** 2 / 2) * dt + par["sigma"] * np.sqrt(dt) * z
    return par["s0"] * np.exp(np.hstack([np.zeros((n_sim, 1)), np.cumsum(incrementos, axis=1)]))


def probabilidade_acima(par: dict, alvo: float, dias: int, usar_tendencia: bool = True) -> float:
    """P(S_T > alvo) = N(d₂), d₂ = [ln(S₀/alvo) + (μ − σ²/2)T] / (σ√T)."""
    mu = par["mu"] if usar_tendencia else 0.0
    t = dias / par["periodos_ano"]
    d2 = (np.log(par["s0"] / alvo) + (mu - par["sigma"] ** 2 / 2) * t) / (par["sigma"] * np.sqrt(t))
    return float(stats.norm.cdf(d2))


# ──────────────────────────────────────────────
# Juros: browniano com reversão à média (Vasicek / Ornstein-Uhlenbeck)
# ──────────────────────────────────────────────

def estimar_vasicek(taxas: pd.Series, periodos_ano: int = 252) -> dict:
    """κ, θ e σ do Vasicek pela regressão AR(1) diária das taxas (em % a.a.)."""
    r = taxas.dropna().astype(float)
    if len(r) < 60:
        raise ValueError("Histórico de taxas insuficiente para estimar o Vasicek (mínimo de 60 dias).")
    reg = stats.linregress(r.values[:-1], r.values[1:])
    b = float(np.clip(reg.slope, 1e-6, 0.999999))
    a = float(reg.intercept)
    residuos = r.values[1:] - (a + b * r.values[:-1])
    kappa = -np.log(b) * periodos_ano
    sigma = float(np.std(residuos, ddof=2) * np.sqrt(2 * kappa / (1 - b ** 2)))
    return {"r0": float(r.iloc[-1]), "data": r.index[-1], "kappa": float(kappa), "theta": a / (1 - b),
            "sigma": sigma, "meia_vida_anos": float(np.log(2) / kappa), "b": b, "periodos_ano": periodos_ano,
            "n": len(r) - 1, "p_reversao": float(_p_raiz_unitaria(r.values))}


def _p_raiz_unitaria(r: np.ndarray) -> float:
    """p-valor aproximado de Dickey-Fuller (H₀: passeio aleatório, sem reversão à média), regressão
    Δrₜ = α + γ·rₜ₋₁ + e com valores críticos de MacKinnon (constante, amostra grande)."""
    dr, defas = np.diff(r), r[:-1]
    reg = stats.linregress(defas, dr)
    t = reg.slope / reg.stderr if reg.stderr > 0 else 0.0
    # interpolação nos valores críticos de MacKinnon: 1% −3,43; 5% −2,86; 10% −2,57
    pontos_t, pontos_p = [-3.96, -3.43, -2.86, -2.57, -1.62, 0.0], [0.001, 0.01, 0.05, 0.10, 0.50, 0.96]
    return float(np.interp(t, pontos_t, pontos_p))


def quantis_vasicek(par: dict, dias: int) -> pd.DataFrame:
    t = np.arange(0, dias + 1) / par["periodos_ano"]
    k = par["kappa"]
    media = par["theta"] + (par["r0"] - par["theta"]) * np.exp(-k * t)
    dp = par["sigma"] * np.sqrt((1 - np.exp(-2 * k * t)) / (2 * k))
    saida = {nome: media + stats.norm.ppf(q) * dp for nome, q in QUANTIS.items()}
    saida["esperado"] = media
    return pd.DataFrame(saida, index=pd.RangeIndex(0, dias + 1, name="passo"))


def simular_vasicek(par: dict, dias: int, n_sim: int = 2000, semente: int = 7) -> np.ndarray:
    """Discretização exata: rₜ₊Δ = θ + (rₜ − θ)·e^{−κΔ} + σ·√((1 − e^{−2κΔ})/(2κ))·Z."""
    k, dt = par["kappa"], 1 / par["periodos_ano"]
    fator, dp = np.exp(-k * dt), par["sigma"] * np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k))
    z = np.random.default_rng(semente).standard_normal((n_sim, dias))
    caminhos = np.empty((n_sim, dias + 1))
    caminhos[:, 0] = par["r0"]
    for t in range(dias):
        caminhos[:, t + 1] = par["theta"] + (caminhos[:, t] - par["theta"]) * fator + dp * z[:, t]
    return caminhos


# ──────────────────────────────────────────────
# Juros futuros: curva prefixada do Tesouro Direto
# ──────────────────────────────────────────────

def ler_precos_taxas_tesouro(conteudo: bytes) -> pd.DataFrame:
    """CSV do Tesouro Transparente -> DataFrame (tipo, vencimento, data, taxa % a.a.) dos prefixados."""
    df = pd.read_csv(io.BytesIO(conteudo), sep=";", decimal=",", encoding="latin-1",
                     usecols=["Tipo Titulo", "Data Vencimento", "Data Base", "Taxa Compra Manha"])
    df = df[df["Tipo Titulo"].isin(PREFIXADOS)].copy()
    df["vencimento"] = pd.to_datetime(df["Data Vencimento"], format="%d/%m/%Y")
    df["data"] = pd.to_datetime(df["Data Base"], format="%d/%m/%Y")
    df["taxa"] = pd.to_numeric(df["Taxa Compra Manha"], errors="coerce")
    return df.dropna(subset=["taxa"])[["Tipo Titulo", "vencimento", "data", "taxa"]]


def baixar_taxas_prefixadas() -> pd.DataFrame:
    req = urllib.request.Request(URL_TESOURO_PRECO_TAXA, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return ler_precos_taxas_tesouro(resp.read())


def taxa_prazo_constante(prefixados: pd.DataFrame, anos: float, desde: str | None = None) -> pd.Series:
    """Taxa prefixada (% a.a.) no prazo fixo de `anos`, interpolada linearmente pelos dias corridos até o
    vencimento dos títulos disponíveis em cada data (fora do intervalo, usa o vencimento mais próximo)."""
    dados = prefixados if desde is None else prefixados[prefixados["data"] >= pd.Timestamp(desde)]
    alvo = anos * 365.25
    serie = {}
    for data, grupo in dados.groupby("data"):
        prazo = (grupo["vencimento"] - data).dt.days.values
        validos = prazo > 20
        if validos.sum() == 0:
            continue
        ordem = np.argsort(prazo[validos])
        serie[data] = float(np.interp(alvo, prazo[validos][ordem], grupo["taxa"].values[validos][ordem]))
    return pd.Series(serie, name=f"Prefixado {anos:g} ano(s)").sort_index()
