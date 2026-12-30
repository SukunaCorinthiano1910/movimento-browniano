"""Aba "Movimento Browniano": GBM para ações, ETFs, FIIs e criptomoedas; Vasicek para juros futuros."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import modulo_browniano as mb
import modulo_cripto as mc
from cotacoes import baixar_fechamentos
from formatacao import brl, pct

CLASSES = ["Ações", "ETFs", "FIIs", "Criptomoedas", "Juros futuros"]
EXEMPLOS = {"Ações": ["PETR4", "VALE3", "ITUB4"], "ETFs": ["BOVA11", "IVVB11"], "FIIs": ["HGLG11", "KNCR11"]}
HORIZONTES = {"1 mês": 21, "3 meses": 63, "6 meses": 126, "1 ano": 252}

CODIGO_GBM = """import numpy as np
from scipy import stats

lr = np.log(precos).diff().dropna()                  # log-retornos diários
sigma = lr.std() * np.sqrt(252)                      # volatilidade anual
mu = lr.mean() * 252 + sigma**2 / 2                  # tendência anual (dS = μS dt + σS dW)

T = dias / 252
mediana = S0 * np.exp((mu - sigma**2 / 2) * T)
esperado = S0 * np.exp(mu * T)
p05, p95 = (S0 * np.exp((mu - sigma**2 / 2) * T + z * sigma * np.sqrt(T)) for z in (-1.645, 1.645))

# trajetórias: S(t+Δt) = S(t)·exp((μ − σ²/2)Δt + σ√Δt·Z)
z = np.random.default_rng(7).standard_normal((n_sim, dias))
caminhos = S0 * np.exp(np.cumsum((mu - sigma**2/2)/252 + sigma*np.sqrt(1/252)*z, axis=1))

# validação: normalidade (Jarque-Bera) e incrementos independentes (AR(1))
p_normal = stats.jarque_bera(lr).pvalue
p_memoria = stats.linregress(lr[:-1], lr[1:]).pvalue"""

CODIGO_VASICEK = """import numpy as np
from scipy import stats

# dr = κ(θ − r)dt + σ dW   ⇔   AR(1) diário: r(t+1) = a + b·r(t) + e
reg = stats.linregress(r[:-1], r[1:])
a, b = reg.intercept, reg.slope
kappa = -np.log(b) * 252                             # velocidade de reversão
theta = a / (1 - b)                                  # nível de longo prazo
res = r[1:] - (a + b * r[:-1])
sigma = res.std(ddof=2) * np.sqrt(2 * kappa / (1 - b**2))
meia_vida = np.log(2) / kappa                        # anos para fechar metade da distância até θ

T = dias / 252
media = theta + (r0 - theta) * np.exp(-kappa * T)
dp = sigma * np.sqrt((1 - np.exp(-2 * kappa * T)) / (2 * kappa))
p05, p95 = media - 1.645 * dp, media + 1.645 * dp"""


@st.cache_data(ttl=1800, show_spinner=False)
def _precos_b3(ticker: str, anos: int) -> pd.Series:
    serie = baixar_fechamentos([ticker], periodo=f"{anos}y", ajustado=True)
    if serie.empty or ticker not in serie:
        raise ValueError(f"Sem cotações de {ticker} no Yahoo Finance.")
    return serie[ticker].dropna()


@st.cache_data(ttl=1800, show_spinner=False)
def _precos_cripto(ativo: str, anos: int) -> pd.Series:
    precos = mc.baixar_precos(f"{anos}y")
    serie = precos[ativo].dropna()
    return (serie * precos["USDBRL"].ffill().reindex(serie.index).ffill().bfill()).rename(ativo)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _curva_prefixada() -> pd.DataFrame:
    return mb.baixar_taxas_prefixadas()


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _taxa(anos_prazo: float, anos_hist: int) -> pd.Series:
    desde = (pd.Timestamp.today() - pd.DateOffset(years=anos_hist)).strftime("%Y-%m-%d")
    return mb.taxa_prazo_constante(_curva_prefixada(), anos_prazo, desde)


def _p(v: float) -> str:
    return "< 0,0001" if v < 1e-4 else f"{v:.4f}".replace(".", ",")


def mostrar():
    st.subheader("🌊 Movimento Browniano: projeção de preços e juros")
    st.latex(r"\text{Preços (GBM):}\ dS = \mu S\,dt + \sigma S\,dW \;\Rightarrow\; "
             r"S_T = S_0\,e^{(\mu - \sigma^2/2)T + \sigma W_T} \qquad "
             r"\text{Juros (Vasicek):}\ dr = \kappa(\theta - r)\,dt + \sigma\,dW")
    st.caption("W é o movimento browniano (passeio aleatório contínuo, W_T ~ N(0, T)). Ações, ETFs, FIIs e "
               "criptomoedas seguem o browniano geométrico de Black-Scholes-Merton. Juros não crescem sem limite e "
               "voltam a níveis médios, por isso usam o browniano com reversão à média de Vasicek.")

    c1, c2, c3, c4 = st.columns(4)
    classe = c1.selectbox("Classe:", CLASSES, key="bm_classe")
    if classe == "Juros futuros":
        prazo = c2.selectbox("Vértice da curva:", [1, 2, 3], format_func=lambda a: f"Prefixado {a} ano(s)",
                             key="bm_prazo")
        ativo = f"Prefixado {prazo} ano(s)"
    elif classe == "Criptomoedas":
        ativo = c2.selectbox("Criptomoeda:", mc.CRIPTOS, key="bm_cripto")
    else:
        opcoes = EXEMPLOS[classe] + ["Outro ticker"]
        ativo = c2.selectbox("Ativo:", opcoes, key=f"bm_ativo_{classe}")
        if ativo == "Outro ticker":
            ativo = c2.text_input("Ticker da B3:", value="", key=f"bm_outro_{classe}").strip().upper()
    rotulo_h = c3.selectbox("Horizonte:", list(HORIZONTES), index=3, key="bm_h")
    if classe == "Juros futuros":
        # κ (velocidade de reversão) só é bem estimado com amostras longas: com 1-2 anos de taxa estável perto de
        # um nível, a regressão "vê" reversão rápida demais
        anos_hist = c4.selectbox("Histórico para estimar:", [3, 5, 10], index=1, key="bm_hist_juros",
                                 format_func=lambda a: f"{a} anos")
    else:
        anos_hist = c4.selectbox("Histórico para estimar:", [1, 2, 3], index=1, key="bm_hist",
                                 format_func=lambda a: f"{a} ano(s)")
    if not ativo:
        st.info("Informe o ticker.")
        return

    if classe == "Juros futuros":
        _juros(prazo, anos_hist, HORIZONTES[rotulo_h], rotulo_h)
    else:
        tendencia = st.toggle("Usar a tendência histórica (μ)", value=False, key="bm_tend",
                              help="Desligado: μ = 0, projeção neutra (o preço mediano cai levemente por σ²/2). "
                                   "Ligado: repete a tendência do histórico, que costuma não se repetir.")
        _precos(classe, ativo, anos_hist, rotulo_h, tendencia)


def _bandas(fig, datas, q, cor, unidade):
    for baixo, alto, opac, nome in (("p05", "p95", 0.16, "Intervalo de 90%"), ("p25", "p75", 0.34, "Intervalo de 50%")):
        fig.add_trace(go.Scatter(x=list(datas) + list(datas[::-1]), y=list(q[alto]) + list(q[baixo][::-1]),
                                 fill="toself", fillcolor=f"rgba({cor},{opac})", line=dict(width=0), name=nome,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=datas, y=q["p50"], mode="lines", name="Mediana", line=dict(color=f"rgb({cor})", width=2.6),
                             hovertemplate="%{x|%d/%m/%Y}: %{y:,.2f}" + unidade + "<extra>mediana</extra>"))


def _layout(fig, titulo, eixo_y):
    fig.update_layout(title=titulo, height=560, font=dict(size=14), title_font=dict(size=19), yaxis_title=eixo_y,
                      hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      margin=dict(t=90, l=70, r=30, b=50))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)")


def _precos(classe, ativo, anos_hist, rotulo_h, tendencia):
    cripto = classe == "Criptomoedas"
    periodos = 365 if cripto else 252
    passos = {21: 30, 63: 91, 126: 182, 252: 365}[HORIZONTES[rotulo_h]] if cripto else HORIZONTES[rotulo_h]
    with st.spinner("Buscando cotações e estimando o modelo..."):
        try:
            serie = _precos_cripto(ativo, anos_hist) if cripto else _precos_b3(ativo, anos_hist)
            par = mb.estimar_gbm(serie, periodos)
        except Exception as erro:
            st.error(f"Não foi possível estimar o modelo para {ativo}: {erro}")
            return
    q = mb.quantis_gbm(par, passos, tendencia)
    caminhos = mb.simular_gbm(par, passos, 2000, tendencia)
    fim = q.iloc[-1]
    s0 = par["s0"]
    p_alta = mb.probabilidade_acima(par, s0, passos, tendencia)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{ativo} em {par['data']:%d/%m/%Y}", brl(s0))
    m2.metric("Volatilidade σ", pct(100 * par["sigma"], 1) + " a.a.")
    m3.metric("Tendência μ (histórica)", pct(100 * par["mu"], 1) + " a.a.",
              "usada" if tendencia else "não usada (μ = 0)", delta_color="off")
    m4.metric(f"P(subir em {rotulo_h})", pct(100 * p_alta, 1), help="N(d₂) da fórmula de Black-Scholes")
    n1, n2, n3 = st.columns(3)
    n1.metric(f"Mediana em {rotulo_h}", brl(fim["p50"]), pct(100 * (fim["p50"] / s0 - 1), 1, sinal=True))
    n2.metric("Valor esperado E[S_T]", brl(fim["esperado"]), pct(100 * (fim["esperado"] / s0 - 1), 1, sinal=True))
    n3.metric("Intervalo de 90%", f"{brl(fim['p05'])} a {brl(fim['p95'])}")

    freq = "D" if cripto else "B"
    datas = pd.date_range(par["data"], periods=passos + 1, freq=freq)
    hist = serie.iloc[-periodos:]
    fig = go.Figure()
    for c in caminhos[:40]:
        fig.add_trace(go.Scatter(x=datas, y=c, mode="lines", line=dict(color="rgba(138,137,133,0.20)", width=1),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Histórico (1 ano)",
                             line=dict(color="#c3c2b7", width=1.8), hovertemplate="%{x|%d/%m/%Y}: R$ %{y:,.2f}<extra></extra>"))
    _bandas(fig, datas, q, "57,135,229", "")
    _layout(fig, f"{ativo}: movimento browniano geométrico para {rotulo_h}", "Preço (R$)")
    st.plotly_chart(fig, use_container_width=True, key="bm_grafico_preco")

    alvo = st.number_input("Probabilidade de terminar acima de (R$):", min_value=0.01, value=float(round(s0 * 1.1, 2)),
                           step=float(max(round(s0 * 0.01, 2), 0.01)), key=f"bm_alvo_{ativo}")
    st.write(f"**P(S_T > {brl(alvo)}) em {rotulo_h} = {pct(100 * mb.probabilidade_acima(par, alvo, passos, tendencia), 1)}**"
             f" · d₂ = [ln(S₀/K) + (μ − σ²/2)T] / (σ√T)")

    st.markdown("#### 📊 O ativo segue um movimento browniano? (p-valores)")
    validacao = pd.DataFrame([
        {"Teste": "Jarque-Bera (H₀: log-retornos normais)", "Estatística": f"curtose em excesso {par['curtose']:.2f}".replace(".", ","),
         "p-valor": _p(par["p_jarque_bera"]),
         "Conclusão": "rejeita: caudas mais pesadas que o modelo" if par["p_jarque_bera"] < 0.05 else "não rejeita a normalidade"},
        {"Teste": "AR(1) (H₀: incrementos independentes)", "Estatística": f"φ = {par['phi']:.3f}".replace(".", ","),
         "p-valor": _p(par["p_ar1"]),
         "Conclusão": "rejeita: há memória de curto prazo" if par["p_ar1"] < 0.05 else "não rejeita: sem memória, como no browniano"},
    ])
    st.dataframe(validacao, hide_index=True, use_container_width=True)
    st.caption(f"{par['n']} log-retornos. Se a normalidade for rejeitada, quedas e altas extremas acontecem mais vezes do "
               "que o GBM prevê: as bandas de 90% subestimam as caudas (use junto com o VaR histórico e o CVaR).")
    with st.expander("🐍 Código Python do movimento browniano geométrico"):
        st.code(CODIGO_GBM, language="python")


def _juros(prazo, anos_hist, passos, rotulo_h):
    with st.spinner("Baixando a curva prefixada do Tesouro Direto (cerca de 15 MB na primeira vez)..."):
        try:
            serie = _taxa(float(prazo), anos_hist)
            par = mb.estimar_vasicek(serie)
        except Exception as erro:
            st.error(f"Não foi possível obter a curva de juros do Tesouro Transparente agora: {erro}")
            return
    q = mb.quantis_vasicek(par, passos)
    caminhos = mb.simular_vasicek(par, passos, 2000)
    fim = q.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Prefixado {prazo} ano(s) em {par['data']:%d/%m/%Y}", pct(par["r0"]) + " a.a.")
    m2.metric("Nível de longo prazo θ", pct(par["theta"]) + " a.a.")
    m3.metric("Reversão κ", f"{par['kappa']:.2f}".replace(".", ","),
              "meia-vida " + f"{par['meia_vida_anos']:.2f}".replace(".", ",") + " ano(s)", delta_color="off")
    m4.metric("Volatilidade σ", f"{par['sigma']:.2f}".replace(".", ",") + " p.p. a.a.")
    n1, n2 = st.columns(2)
    n1.metric(f"Taxa esperada em {rotulo_h}", pct(fim["esperado"]) + " a.a.",
              f"{fim['esperado'] - par['r0']:+.2f}".replace(".", ",") + " p.p.", delta_color="off")
    n2.metric("Intervalo de 90%", f"{pct(fim['p05'])} a {pct(fim['p95'])} a.a.")

    datas = pd.bdate_range(par["data"], periods=passos + 1)
    fig = go.Figure()
    for c in caminhos[:40]:
        fig.add_trace(go.Scatter(x=datas, y=c, mode="lines", line=dict(color="rgba(138,137,133,0.20)", width=1),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=serie.index, y=serie.values, mode="lines", name="Histórico",
                             line=dict(color="#c3c2b7", width=1.8), hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}%<extra></extra>"))
    _bandas(fig, datas, q, "235,104,52", "%")
    fig.add_hline(y=par["theta"], line=dict(color="rgba(128,128,128,0.8)", dash="dot"), annotation_text="θ (longo prazo)")
    _layout(fig, f"Juros prefixados de {prazo} ano(s): Vasicek para {rotulo_h}", "Taxa (% a.a.)")
    st.plotly_chart(fig, use_container_width=True, key="bm_grafico_juros")

    alvo = st.number_input("Probabilidade de a taxa terminar acima de (% a.a.):", value=float(round(par["r0"] + 1, 2)),
                           step=0.25, key=f"bm_alvo_juros_{prazo}")
    dp = (fim["p95"] - fim["p05"]) / (2 * 1.645)
    st.write(f"**P(r_T > {pct(alvo)}) em {rotulo_h} = {pct(100 * stats.norm.sf(alvo, fim['esperado'], dp), 1)}**"
             " · no Vasicek, r_T é normal com a média e o desvio acima")

    st.markdown("#### 📊 Há reversão à média? (p-valor)")
    st.dataframe(pd.DataFrame([{
        "Teste": "Dickey-Fuller (H₀: passeio aleatório, sem reversão)", "Estatística": f"b = {par['b']:.4f}".replace(".", ","),
        "p-valor (aprox.)": _p(par["p_reversao"]),
        "Conclusão": ("rejeita: a taxa reverte à média, como no Vasicek" if par["p_reversao"] < 0.05 else
                      "não rejeita: no período a taxa se comportou quase como passeio aleatório; θ e κ são incertos"),
    }]), hide_index=True, use_container_width=True)
    st.caption(f"{par['n']} variações diárias. Fonte: taxas de compra do Tesouro Prefixado (LTN) e com juros semestrais "
               "(NTN-F), interpoladas no prazo fixo; aproximam a curva de DI futuro da B3. No Vasicek a taxa pode, em "
               "teoria, ficar negativa; com taxas na casa de 14% isso é irrelevante.")
    with st.expander("🐍 Código Python do Vasicek (browniano com reversão à média)"):
        st.code(CODIGO_VASICEK, language="python")
