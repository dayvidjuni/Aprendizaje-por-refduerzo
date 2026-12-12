# Fórmulas utilizadas

## Retorno descontado

G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + … = Σ_{k≥0} γ^k r_{t+k+1}

## Ecuación de Bellman de optimalidad

Q*(s, a) = E[ r + γ max_{a'} Q*(s', a') ]

## Actualización de Q-Learning

Q(s, a) ← Q(s, a) + α [ r + γ max_{a'} Q(s', a') − Q(s, a) ]

## Objetivo temporal de DQN

y = r + γ (1 − d) max_{a'} Q_{θ⁻}(s', a')

## Objetivo temporal de Double DQN

a* = argmax_{a'} Q_θ(s', a')
y = r + γ (1 − d) Q_{θ⁻}(s', a*)

d = 1 solo si el episodio terminó por choque, salida del área o reposo. Si fue truncado por el límite de 1 000 pasos, d = 0.

Propiedad: Q_{θ⁻}(s', a*) ≤ max_{a'} Q_{θ⁻}(s', a'), por lo que el objetivo de Double DQN nunca supera al de DQN para la misma transición.

## Pérdida de entrenamiento

L(θ) = media sobre el lote de ℓ_Huber( y − Q_θ(s, a) )
ℓ_Huber(x) = ½ x² si |x| ≤ 1; |x| − ½ en otro caso.

## Exploración ε-greedy

ε_e = max(0.01, 1.0 · 0.99^e), donde e es el número de episodio.
Con probabilidad ε se elige una acción al azar; en otro caso argmax_a Q_θ(s, a).

## Sesgo de los valores Q

sesgo = (1/N) Σ_t [ Q_θ(s_t, a_t) − G_t ]

Se calcula por episodio greedy de sondeo y se promedia entre episodios. En los truncados se excluyen del promedio los últimos 300 pasos. Tanto Q como G se promedian sobre los mismos pasos y G incorpora las recompensas observadas hasta el corte. La cola posterior al corte queda sin observar.

## Objetivo recortado de PPO

r_t(θ) = π_θ(a_t | s_t) / π_θ_ant(a_t | s_t)
L^CLIP(θ) = E_t[ min( r_t(θ) Â_t , clip(r_t(θ), 1 − ε, 1 + ε) Â_t ) ], con ε = 0.2

## Ventaja generalizada, GAE

δ_t = r_t + γ V(s_{t+1}) − V(s_t)
Â_t = Σ_{l≥0} (γλ)^l δ_{t+l}, con γ = 0.99 y λ = 0.95

## Distribución de Poisson

P(D = k) = λ^k e^{−λ} / k!, con media y varianza iguales a λ.

## Dinámica diaria del inventario

recibido_t = min(q_t, C − I_t), con C = 150
disponible_t = I_t + recibido_t
vendido_t = min(disponible_t, D_t)
faltante_t = D_t − vendido_t
I_{t+1} = disponible_t − vendido_t

## Recompensa del inventario

r_t = p · vendido_t − c · recibido_t − K · 1[recibido_t > 0] − h · I_{t+1} − b · faltante_t + v · I_{t+1} · 1[t = T]

p = 12, c = 6, K = 40, h = 0.2, b = 4, v = 6, T = 60.

## Política (s, S)

q_t = S − I_t si I_t ≤ s; q_t = 0 si I_t > s. El resultado se redondea al múltiplo de 5 más cercano, igual que las acciones de PPO.

## Métricas

- Nivel de servicio = Σ vendido / Σ demanda.
- Inventario promedio = (1/T) Σ I_{t+1}.
- Tasa de éxito LunarLander = proporción de episodios con retorno ≥ 200.

## Estadística

- t de Welch: t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂).
- d de Cohen: d = (x̄₁ − x̄₂) / √((s₁² + s₂²)/2).
- Intervalo de confianza bootstrap: percentiles 2.5 y 97.5 de 10 000 remuestreos de la media.
- Mann-Whitney y Wilcoxon de rangos con signo para comparaciones no paramétricas, independientes y pareadas respectivamente.
