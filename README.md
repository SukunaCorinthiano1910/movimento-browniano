# Movimento Browniano

App em [Streamlit](https://streamlit.io) que projeta preços e juros com movimento browniano e mostra se o modelo combina com os dados.

## O que ele faz

- **Preços (ações, ETFs, FIIs e cripto):** browniano geométrico, o modelo de Black-Scholes-Merton.
- **Juros futuros:** modelo de Vasicek, com reversão à média.
- **Projeção** de 1 mês a 1 ano: mediana, valor esperado, intervalo de 90% e probabilidade de passar de um alvo.
- **Testes de validade com p-valor:** normalidade (Jarque-Bera) e independência dos retornos (AR(1)).

## Como rodar

Precisa de Python 3.9 ou mais novo.

```bash
git clone https://github.com/SukunaCorinthiano1910/movimento-browniano.git
cd movimento-browniano
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Os preços vêm do Yahoo Finance e as taxas prefixadas do Tesouro Transparente.

## Limitações

- Os retornos reais têm caudas mais grossas que as da normal: o modelo subestima eventos extremos.
- A tendência histórica é estimada com muita incerteza.
- As taxas do Tesouro Prefixado são uma aproximação da curva de DI futuro.
- É uma análise educacional, não uma recomendação de investimento.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Ponto de entrada do Streamlit |
| `aba_browniano.py` | Tela |
| `modulo_browniano.py` | Estimação, simulação e testes |
| `modulo_cripto.py` | Preços de cripto e câmbio |
| `cotacoes.py` | Cotações da B3 |
| `formatacao.py` | Números no padrão brasileiro (R$ 1.234,56) |
| `test_*.py` | Testes (sem internet) |
| `pagina.py` | Evita a tradução automática do navegador, que deixa textos desatualizados na tela |

## Contribuindo

Ideias, correções e melhorias são bem-vindas. Bons pontos de partida:

- saltos (modelo de Merton);
- volatilidade estocástica (Heston).

Para contribuir:

1. Faça um *fork* e crie um branch para a sua mudança.
2. Rode os testes: `python -m pytest -q`.
3. Abra um *pull request* explicando o que mudou e por quê.

## Licença

[MIT](LICENSE): use, modifique e distribua à vontade, mantendo o aviso de autoria.
