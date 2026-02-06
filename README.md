# ☣️ Expected Short Fall

En este notebook nos vamos a centrar en explicar la métrica del Short Fall, métrica que ha ganado popularidad y uso como forma de medir el riesgo de una cartera desde la crisis financiera de 2008. Vamos a ver el concepto, cómo se calcula, y finalmente una aplicación a la cartera de las 7 mágnificas.

---

## Definición:
El Expected Short Fall or el Conditional Value At Risk es una medida de riesgo financiero que cuantifica la pérdida promedio que se esperaría experimentar en el peor $p$% de los casos, superando el umbral del Value-at-Risk (VaR).

Matematicamente, sea $X$ una variable aleatoria que representa las ganancias/pérdidas (Profit & Loss) de una cartera en un horizonte temporal determinado. Se define el Expected Shortfall como:
$$
\text{ES}_\alpha(X) = E[-X | X \le q_\alpha(X)] = -\frac{1}{\alpha} \int_0^\alpha q_X(p) \, dp
$$
Donde $q_X(p)$ es la función cuantílica de $X$ (la inversa de la función de distribución acumulada).

<img src="distribucion.png" width = 700>

---

## Cómo Calcularlo

En primer lugar descargamos los datos históricos de APPLE para mostrar los tres métodos.


```python
import yfinance as yf
import pandas as pd
import numpy as np

ticker = "AAPL"
data = yf.download(ticker,start = "2017-01-01",group_by="Ticker",progress = False, auto_adjust= True)[ticker]
returns = data["Close"].pct_change().dropna().values
```


```python
data = yf.download(ticker,start = "2017-01-01",group_by="Ticker",progress = False, auto_adjust= True)[ticker] #type: ignore
returns = data["Close"].pct_change().dropna().values

# calculamos el var 
confidence_level = 0.95
var = np.percentile(returns, q = (1- confidence_level)* 100)

# calculamos la media de los valores por debajo del var
ES_historic = np.mean(returns[returns <= var])

print(f"ES Histórico ({confidence_level*100}%): {ES_historic * 100:.2f}%")
```

### 1️⃣ Método Histórico

Ordenamos los datos del historicos y calculamos el promedio de las peores perdidas


```python
# calculamos el var 
confidence_level = 0.95
var = np.percentile(returns, q = (1- confidence_level)* 100)

# calculamos la media de los valores por debajo del var
ES_historic = np.mean(returns[returns <= var])

print(f"ES Histórico ({confidence_level*100}%): {ES_historic * 100:.2f}%")
```

    ES Histórico (95.0%): -4.27%
    

### 2️⃣ Método Paramétrico (Varianza-Covarianza)
Este método asume que los retornos siguen una Distribución Normal. Es muy rápido computacionalmente, pero puede subestimar el riesgo si tus datos tienen "colas pesadas" (eventos extremos frecuentes), lo cual es común en finanzas. Se define como:
$$
ES = \mu - \sigma \cdot \frac{f(\Phi^{-1}(\alpha))}{\alpha}
$$
Donde:
- $\mu$: Media de los retornos.
- $\sigma$: Desviación estándar.
- $f$: Función de densidad de probabilidad (PDF) estándar.
- $\Phi^{-1}$: Inversa de la función de distribución acumulada (PPF).


```python
from scipy.stats import norm
import numpy as np

confidence_level = 0.95
alpha = 1 - confidence_level

# calculamos los parametros
mu = np.mean(returns)
sigma = np.std(returns)

# calculamos PPF(alpha)
z_score = norm.ppf(alpha)
# aplicmaos la funcion de densidad
pdf_val = norm.pdf(z_score)

# calculamos usando la formula
ES_parametric = mu - sigma * (pdf_val / alpha)

print(f"ES Paramétrico ({confidence_level*100}%): {ES_parametric * 100:.2f}%")
```

    ES Paramétrico (95.0%): -3.74%
    

### 3️⃣ Método de Monte Carlo
Generamos miles de escenarios futuros basados en parámetros estadísticos y luego aplicamos el método histórico sobre esos datos simulados.


```python
import numpy as np
# calculamos los parametros
confidence_level = 0.95
n_simulaciones = 10000
mu = np.mean(returns)
sigma = np.std(returns)

#generamos simulaciones
simulaciones = np.random.normal(mu, sigma, n_simulaciones)

# calculamos usando la misma logica que en el historico
var_sim = np.percentile(simulaciones, (1 - confidence_level) * 100)
ES_montecarlo = simulaciones[simulaciones <= var_sim].mean()

print(f"ES Monte Carlo ({confidence_level*100}%): {ES_montecarlo * 100:.2f}%")
```

    ES Monte Carlo (95.0%): -3.74%
    

---

## Provisión de Capital según la normativa Basilea III. Ejemplo con la cartera de las 7 magníficas

La crisis financiera de 2008 expuso un fallo fatal en la gestión de riesgos bancaria: el uso del **VaR (Valor en Riesgo)**.

* **El Problema del VaR:** Te decía: *"Con un 99% de confianza, no perderás más de \$1M"*. Pero guardaba silencio sobre el 1% restante. No distinguía si la quiebra sería de \$1.1M o de \$100M. Era "ciego en la cola" (tail risk).
* **La Ilusión de Liquidez:** Asumía que cualquier activo se podía vender en **10 días**. Cuando el mercado se congeló, esto demostró ser falso.

Basilea III introduce un nuevo estándar más estricto con dos pilares matemáticos fuertes.

Se pasa del VaR a Expected Shortfall (ES)
* **Nivel:** Se calcula al **97.5%**.
* **Ventaja:** Captura la magnitud del desastre (eventos extremos) y es una métrica coherente.

Y se introducen horizontes de Liquidez Variables ($LH_j$)
Ya no todo son 10 días. El regulador penaliza la dificultad de vender un activo sin mover su precio. Los activos se clasifican y el riesgo se escala:

| Activo | Horizonte ($LH$) | Ejemplo |
| :--- | :---: | :--- |
| **Large Cap** | **10 días** | Apple, Microsoft |
| **Small Cap** | **20 días** | Acciones menos líquidas |
| **Crédito HY** | **40-60 días** | Bonos basura |
| **Volatilidad**| **120 días** | Derivados complejos |


Para calcular cuanto debe el fondo provisionarse de capital en su actividad de inversión, se sigue la siguiente formula:

$$Capital_{Total} = \underbrace{(m_c \times IMCC)}_{\text{Riesgo Modelizable}} + \underbrace{SES}_{\text{No Modelizable}} + \underbrace{DRC}_{\text{Riesgo de Impago}}$$

Donde:
- $IMCC$ (Internal Model Capital Charge): Es el Expected Shortfall extresado.
- $m_c$ (Multiplicador): Factor punitivo (mínimo 1.5x) determinado por el Backtesting. Si tu modelo falla en predecir pérdidas (zona roja), este número sube, encareciendo todo el capital.
- $SES$ (Non-Modellable Risk Factors): Recargo por activos con pocos datos.
- $DRC$ (Default Risk Charge): Capital por si el emisor quiebra repentinamente (Jump-to-Default).


En nuestro caso, tratamos con acciones muy liquidas y de grán capitalización, por lo que se valoraran con las mejores condiciones posibles.
De igual forma, contamos con datos suficientes para modelarlas, y por tanto entran en la categoria de acciones modelables.


```python
import numpy as np
import pandas as pd

def calculate_montecarlo(prev_data,weights, horizon = 10, sims = 1000, confidence_level=0.975):
    # calculamos la matriz de covarianza de la ventana
    cov_matrix = prev_data.cov().values
    
    # matriz de cholesky
    L = np.linalg.cholesky(cov_matrix)
    
    # inicializamos una matriz de dimension nºsims x nºtickers
    sim_prices = np.ones((sims, len(weights)))
    
    # Grados de libertad
    df = 5

    # simulamos día a día hasta el horizonte
    for _ in range(horizon):
        # generamos variables aleatorias t-Student y divimos entre la desviación estándar de la distribución t-Student
        Z = np.random.standard_t(df, size=(sims, len(weights))) / np.sqrt(df / (df - 2))
        
        # multiplicamos por la matriz de cholesky
        daily_log_returns = Z @ L.T
        
        # simulamos los precios
        sim_prices = sim_prices * np.exp(daily_log_returns)
    
    # Retorno acumulado simulado
    simulated_returns = sim_prices @ weights - 1
    
    # Calculamos VaR
    var_value = np.percentile(simulated_returns, (1 - confidence_level) * 100)

    # calculamos el expected shoty
    es = np.mean(simulated_returns[simulated_returns <= var_value])
    
    return es,var_value
```


```python
import yfinance as yf
tickers = ["AAPL","AMZN","GOOG","META","MSFT","NVDA","TSLA"]

# descargamos los datos
data = yf.download(tickers, start="2015-01-01", progress=False,auto_adjust=True)["Close"]
data = data.ffill()

# calculamos los log returns
log_returns = np.log(data.pct_change().dropna() + 1)

N_tickers = len(tickers)

# DEFINIMOS LA CARTERA
stocks_dict = {
    "AAPL": 1220,
    "AMZN": 1200,
    "GOOG": 3000,
    "META": 295,
    "MSFT": 1000,
    "NVDA": 500,
    "TSLA": 500
}

stocks = np.array([stocks_dict[ticker] for ticker in tickers])
position_values = (stocks * data.iloc[-1]).values
portfolio_value = np.sum(position_values)

weights = position_values / portfolio_value

window_size = 250

# aqui guardaremos los resultados
es_results = []
dates = []

# Iteramos desde el día 250 hasta el final
print("Iniciando simulación...")
print("===============")
print(f"Valor Actual de la Cartera: {portfolio_value:.2f} $")

for i in range(window_size, len(log_returns)):
    window_data = log_returns.iloc[i-window_size : i]
    
    es,var = calculate_montecarlo(window_data, weights, sims=1000)

    es_results.append(es)
    dates.append(log_returns.index[i])

# creamos una serie para analizar los resultados
rolling_es_series = pd.Series(es_results, index=dates)

min_value = rolling_es_series.min()
min_index = rolling_es_series.argmin()

es_tensioned =  -min_value * portfolio_value

print(f"Expected Shortfall Tensionado para periodo de 10 días: {es_tensioned:.2f} $")
print(f"Fechas del tramo tensionado: {dates[min_index-250]} - {dates[min_index]}")
print("===============")
```

    Iniciando simulación...
    ===============
    Valor Actual de la Cartera: 2550277.92 $
    Expected Shortfall Tensionado para periodo de 10 días: 492019.11 $
    Fechas del tramo tensionado: 2020-02-10 00:00:00 - 2021-02-05 00:00:00
    ===============
    

Ahora hacemos el backtesting para obtener $m_c$, Se tiene que hacer el backtest sobre los ultimos 250 días de negociación y con un nivel de confianza al 99%


```python
window_size = 250

breaches = []

for i in range(250):
    price_index = len(data) - i
    # tomamos los datos de los 50 dias anteriores
    prev_data = log_returns.iloc[price_index - window_size:price_index]
    # calculamos el ES y el VaR (solo nos interesa el VaR)
    es,var = calculate_montecarlo(prev_data,weights,horizon = 1,sims = 1000,confidence_level=0.99)
    # verificamos el variacion real ha caido más
    current_price = data.iloc[i] @ weights
    future_price = data.iloc[i + 1] @ weights
    real_change = (current_price / future_price) - 1

    if real_change < var:
        breaches.append(1)
    else:
        breaches.append(0)

# examinamos los resultados
breaches = np.array(breaches)
print(f"\n--- RESULTADOS BACKTEST para los últimos 250 dias ---")
print("Numero de fallos: ",breaches.sum())
print("Tasa de fallo: ",breaches.mean())


```

    
    --- RESULTADOS BACKTEST para los últimos 250 dias ---
    Numero de fallos:  3
    Tasa de fallo:  0.012
    

Para obtener el multiplicador nos fijamos en la tabla:

| Zona | Número de Excepciones (VaR 99%) | Multiplicador (m_c) | Consecuencia |
| :--- | :--- | :--- | :--- |
| Verde | 0 - 4 | 1.50 | Modelo aceptado. Sin penalización adicional. |
| Ámbar | 5 | 1.70 | Escrutinio supervisor. |
| Ámbar | 6 | 1.76 | Aumento del multiplicador. |
| Ámbar | 7 | 1.83 | Aumento del multiplicador. |
| Ámbar | 8 | 1.88 | Aumento del multiplicador. |
| Ámbar | 9 | 1.92 | Máximo escrutinio antes del fallo. |
| Roja | 10 o más | 2.00+ | **Fallo del Modelo.** La mesa pierde la aprobación IMA y debe usar SA. |

Ahora vamos a calcular el riesgo de quiebra (DRC)


```python
import numpy as np
import pandas as pd
import scipy.stats as stats

# definimos las probabilidades de quiebra de cada empresa en un año
pd_dict = {
    "AAPL": 0.0005, 
    "AMZN": 0.0020,
    "GOOG": 0.0010,
    "META": 0.0030,
    "MSFT": 0.0005,
    "NVDA": 0.0030,
    "TSLA": 0.0150 
}

# vector de probs
pds = np.array([pd_dict[t] for t in tickers])

# perdida en caso de quiebra (en este caso 100%)
lgd = 1.0 

# convertimos cada probabilidad en un umbral de Z que nos sirve de limite inferior
default_thresholds = stats.norm.ppf(pds)

num_simulations = 100_000 # se necesitan muchas simulaciones para eventos raros
horizon_one_year = 1 

# matriz de covarianza y descomposicion de cholesky
corr_matrix = log_returns.corr().values
L = np.linalg.cholesky(corr_matrix) 


# generamos las variables aleatorias
uncorrelated_randoms = np.random.standard_normal((num_simulations, N_tickers))
# multiplicamos por la matriz de cholesky
correlated_factors = uncorrelated_randoms @ L.T

# comprobamos cuando ha habido default 
default_events = correlated_factors < default_thresholds

# calculamos las perdidas
losses = default_events * position_values * lgd # cada fila es lo que hemos perdido por cada empresa en ese escenario

# sumamos las filas para hallar las perdidas del portfolio en cada simulacion
portfolio_losses = losses.sum(axis=1)

# el DRC suele ser el VaR al 99.9% a 1 año (Nivel muy alto de confianza)
confidence_level = 0.999
drc_capital = np.percentile(portfolio_losses, confidence_level * 100)

# --- RESULTADOS ---
print(f"\n--- RESULTADOS ESTIMACIÓN DRC (Cartera de ${portfolio_value:,.0f}) ---")
print(f"Número de simulaciones: {num_simulations}")
print(f"Horizonte: 1 año")
print(f"Nivel de Confianza: {confidence_level*100}%")
print(f"Capital reversado para la provision de quiebra: {drc_capital:.2f}$")
print("-" * 30)
```

    
    --- RESULTADOS ESTIMACIÓN DRC (Cartera de $2,550,278) ---
    Número de simulaciones: 100000
    Horizonte: 1 año
    Nivel de Confianza: 99.9%
    Capital reversado para la provision de quiebra: 960840.00$
    ------------------------------
    

Por tanto, y recuperando la formula tenemos:
$$Capital_{Total} = \underbrace{(m_c \times IMCC)}_{\text{Riesgo Modelizable}} + \underbrace{DRC}_{\text{Riesgo de Impago}}$$

donde hemos calculado que:
- $m_c = 1.5$
- $IMMC = 492.019,11$ $
- $DRC = 960.840,04$ $


```python
total_capital = 1.5 * es_tensioned + drc_capital

print("="*20)
print(f"CAPITAL TOTAL A PROVISIONAR: {total_capital:.2f}$")
print("="*20)

```

    ====================
    CAPITAL TOTAL A PROVISIONAR: 1698868.67$
    ====================
    
