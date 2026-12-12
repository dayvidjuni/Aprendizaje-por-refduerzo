import { Tex } from '../components/Tex'
import { SectionTitle } from '../components/Status'

const LUNAR_HP: [string, string, string][] = [
  ['Episodios de entrenamiento', '600', 'Exigido por el reto, idéntico para ambos algoritmos'],
  ['Arquitectura', '8 → 256 → 256 → 4, ReLU', 'Capacidad suficiente para el espacio continuo de 8 variables'],
  ['Optimizador y tasa de aprendizaje', 'Adam, 5 × 10⁻⁴', 'Valor habitual en DQN para entornos de control pequeños'],
  ['Factor de descuento γ', '0.99', 'Horizonte efectivo de unos 100 pasos, suficiente para el descenso'],
  ['Memoria de repetición', '100 000 transiciones', 'Cubre cientos de episodios recientes'],
  ['Tamaño de lote', '128', 'Equilibrio entre ruido del gradiente y costo'],
  ['Pasos aleatorios iniciales', '1 000', 'Llenar la memoria antes de aprender'],
  ['Frecuencia de entrenamiento', 'cada 4 pasos', 'Práctica estándar desde Mnih et al. 2015'],
  ['Actualización de la red objetivo', 'copia completa cada 1 000 pasos', 'Objetivo estable entre copias'],
  ['Exploración ε', '1.0 → 0.01, factor 0.99 por episodio', 'Explota casi siempre desde el episodio 460'],
  ['Pérdida', 'Huber, recorte de gradiente 10', 'Robusta frente a errores grandes'],
  ['Semillas de entrenamiento', '0, 1, 2, 3, 4', 'Cinco repeticiones independientes por algoritmo'],
]

const PPO_HP: [string, string][] = [
  ['Pasos de entrenamiento histórico', '600 000 solicitados, 602 112 reales'],
  ['Entornos paralelos', '8'],
  ['Pasos por entorno y actualización', '512'],
  ['Tamaño de minilote y épocas', '256 y 10'],
  ['Tasa de aprendizaje', '3 × 10⁻⁴'],
  ['γ y λ de GAE', '0.99 y 0.95'],
  ['Recorte ε', '0.2'],
  ['Coeficiente de entropía', '0.01'],
  ['Red del actor y del crítico', '3 → 64 → 64'],
  ['Escala de recompensa', 'beneficio × 0.01, solo durante el entrenamiento'],
  ['Semillas', '0, 1, 2 por escenario'],
]

export default function Methodology() {
  return (
    <div className="page">
      <SectionTitle num="Diseño experimental" title="Metodología experimental">
        Esta sección describe cómo se plantearon los problemas, qué se midió y qué decisiones se tomaron para que las comparaciones sean justas.
      </SectionTitle>

      <section className="section">
        <h2>Reto 3 · LunarLander-v3</h2>
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <div className="prose">
            <p>
              El estado contiene la posición horizontal y vertical, las velocidades, el ángulo, la velocidad angular y dos indicadores de contacto de las patas. Las acciones son cuatro: no hacer nada, encender el propulsor lateral que empuja a la izquierda, el motor principal o el lateral que empuja a la derecha. La recompensa la define Gymnasium y premia acercarse a la plataforma con poca velocidad y en posición horizontal, otorga +100 al quedar en reposo y −100 al chocar.
            </p>
            <p>
              Un episodio <strong>termina</strong> por choque, por salir del área o por quedar en reposo; en esos casos el objetivo no suma valor futuro. Un episodio se <strong>trunca</strong> al llegar a 1 000 pasos; el estado siguiente conserva su valor futuro porque el corte no forma parte de la física.
            </p>
            <Tex block>{"y_t = r_t + \\gamma\\,(1 - \\text{terminado}_t)\\,\\hat Q(s_{t+1})"}</Tex>
            <p>
              Ambos algoritmos comparten el mismo código, los mismos hiperparámetros y la misma secuencia de semillas por episodio. La única diferencia es la línea que calcula <Tex>{'\\hat Q(s_{t+1})'}</Tex>.
            </p>
            <h3>Medición del sesgo de los valores Q</h3>
            <p>
              En cada checkpoint se ejecutan 10 episodios de sondeo sin exploración, con las semillas 50 000 a 50 009, iguales para ambos algoritmos. Para cada estado visitado se compara el valor predicho de la acción elegida con el retorno descontado que realmente se obtuvo desde ese estado.
            </p>
            <Tex block>{'\\text{sesgo} = \\frac{1}{N}\\sum_t \\left[Q_\\theta(s_t, a_t) - G_t\\right], \\quad G_t = \\sum_{k \\ge 0} \\gamma^k r_{t+k+1}'}</Tex>
            <p>
              En episodios truncados se excluyen los últimos 300 pasos del promedio. Las recompensas observadas hasta el corte entran en el retorno descontado. La diferencia Q − G describe los estados visitados por cada política y depende de la cola sin observar.
            </p>
            <h3>Evaluación</h3>
            <p>
              El modelo final de cada semilla se evalúa sin exploración en 100 episodios con las semillas 10 000 a 10 099. Cada checkpoint se evalúa en 20 episodios. Se considera éxito un episodio con retorno de al menos 200, el umbral de Gymnasium, y se registran por separado los aterrizajes, los choques y los tiempos agotados. La comparación estadística usa como unidad la media de cada semilla de entrenamiento, con prueba t de Welch, prueba de Mann-Whitney y tamaño de efecto de Cohen.
            </p>
          </div>
          <div className="panel">
            <div className="panel-head">
              <h3>Hiperparámetros DQN y Double DQN</h3>
            </div>
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Parámetro</th>
                    <th>Valor</th>
                  </tr>
                </thead>
                <tbody>
                  {LUNAR_HP.map(([k, v, why]) => (
                    <tr key={k} title={why}>
                      <td style={{ whiteSpace: 'normal' }}>
                        {k}
                        <div className="muted" style={{ fontSize: '0.75rem' }}>{why}</div>
                      </td>
                      <td className="num" style={{ whiteSpace: 'normal' }}>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <h2>Reto 5 · Inventario con demanda Poisson</h2>
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <div className="prose">
            <p>Cada día ocurre la misma secuencia de eventos, definida explícitamente:</p>
            <ol>
              <li>El agente observa el inventario, el día de la semana y el tiempo restante y decide pedir <Tex>{'q_t \\in \\{0, 5, \\dots, 100\\}'}</Tex>.</li>
              <li>El pedido llega de inmediato, antes de abrir; si no cabe en el almacén de 150 unidades, solo se recibe y se paga lo que cabe. Esta reposición inmediata es una simplificación deliberada.</li>
              <li>Llega la demanda <Tex>{'D_t \\sim \\text{Poisson}(\\lambda_{d(t)})'}</Tex>. Se vende <Tex>{'\\min(I_t + q^{rec}_t, D_t)'}</Tex>.</li>
              <li>La demanda no atendida se pierde y se penaliza; no se acumula para el día siguiente.</li>
              <li>Se cobra el almacenamiento de lo que queda al cierre.</li>
            </ol>
            <Tex block>{'r_t = p\\,v_t - c\\,q^{rec}_t - K\\,\\mathbb{1}[q^{rec}_t > 0] - h\\,I_{t+1} - b\\,u_t + c\\,I_{t+1}\\mathbb{1}[t = 60]'}</Tex>
            <p>
              Con precio <Tex>{'p = 12'}</Tex>, costo unitario <Tex>{'c = 6'}</Tex>, costo fijo <Tex>{'K = 40'}</Tex>, almacenamiento <Tex>{'h = 0.2'}</Tex> y penalización <Tex>{'b = 4'}</Tex>. El episodio termina al cierre del día 60 y se abona el valor residual al costo de compra. El inventario inicial se sortea entre 20 y 60 unidades.
            </p>
            <p>Los resultados usan los modelos históricos. Estos recibieron inventario y día semanal, y se entrenaron con el horizonte marcado como truncamiento. El entorno actual incorpora el tiempo restante y termina al liquidar el inventario.</p>
            <h3>Comparación justa</h3>
            <ul>
              <li>Ambas políticas usan el mismo espacio de acciones, pedidos en múltiplos de 5.</li>
              <li>La política (s, S) se ajusta por búsqueda exhaustiva con 100 escenarios de calibración, semillas 10 000 a 10 099.</li>
              <li>PPO se entrena con semillas propias, distintas de las de evaluación.</li>
              <li>La evaluación usa 200 escenarios, semillas 900 000 a 900 199, con la misma secuencia de demanda y el mismo inventario inicial para ambas políticas.</li>
              <li>PPO actúa de forma determinista durante la evaluación.</li>
              <li>Se prueba además la robustez: modelos ajustados al escenario estable evaluados con demanda alta y estacional.</li>
            </ul>
          </div>
          <div className="panel">
            <div className="panel-head">
              <h3>Hiperparámetros PPO</h3>
              <span className="eyebrow">Stable-Baselines3</span>
            </div>
            <table className="data">
              <tbody>
                {PPO_HP.map(([k, v]) => (
                  <tr key={k}>
                    <td style={{ whiteSpace: 'normal' }}>{k}</td>
                    <td className="num" style={{ whiteSpace: 'normal' }}>{v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="panel-head" style={{ marginTop: 18 }}>
              <h3>Escenarios de demanda</h3>
            </div>
            <table className="data">
              <thead>
                <tr>
                  <th>Escenario</th>
                  <th>λ de lunes a domingo</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>estable</td>
                  <td className="num">20 todos los días</td>
                </tr>
                <tr>
                  <td>estacional</td>
                  <td className="num">14, 16, 18, 20, 26, 30, 16</td>
                </tr>
                <tr>
                  <td>alta</td>
                  <td className="num">32 todos los días</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="section">
        <h2>Limitaciones</h2>
        <div className="grid-2">
          <ul className="prose" style={{ margin: 0 }}>
            <li>Cinco semillas por algoritmo permiten detectar solo diferencias grandes entre DQN y Double DQN.</li>
            <li>Se evaluó una sola configuración de hiperparámetros, compartida por ambos algoritmos; otra configuración podría favorecer a cualquiera de ellos.</li>
            <li>El sesgo de Q se mide sobre la política greedy y en los estados que esa política visita, no en todo el espacio de estados.</li>
          </ul>
          <ul className="prose" style={{ margin: 0 }}>
            <li>El inventario usa reposición inmediata, un solo producto y ventas perdidas; un sistema real tiene plazos de entrega y varios productos.</li>
            <li>La política (s, S) se calibró en una rejilla de umbrales fijos. Los intervalos de evaluación describen la variación de demanda para los modelos entrenados.</li>
            <li>Los parámetros económicos son ilustrativos y no provienen de una empresa concreta.</li>
          </ul>
        </div>
      </section>
    </div>
  )
}
