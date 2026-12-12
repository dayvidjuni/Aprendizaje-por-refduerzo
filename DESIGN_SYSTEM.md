# Sistema de diseño

Identidad sobria de laboratorio impreso: papel marfil, tinta carbón y acentos tierra. Se evitan fondos azul oscuro, neón, degradados azul violeta, exceso de vidrio esmerilado, emojis como íconos y páginas hechas solo de tarjetas.

## Paleta base

| Token | Valor | Uso |
|---|---|---|
| `--ivory` | #F5F1E8 | fondo general |
| `--paper` | #FBF8F1 | paneles |
| `--sand` | #ECE5D6 | superficies secundarias |
| `--line` / `--line-strong` | #D6CDBB / #B9AE98 | bordes y reglas |
| `--carbon` | #292923 | texto principal |
| `--terracota` | #C46642 | acento principal, botones, DQN y PPO |
| `--ambar` | #D6AA57 | acento secundario, política (s, S) |
| `--oliva` | #76876A | estados correctos, navegación activa |
| `--space` | #1D1B17 | cielo del lienzo lunar, casi negro cálido |

Cada acento tiene una versión `-ink` para texto sobre fondo claro y una `-soft` para rellenos.

## Colores de series en gráficas

Ajustados para contraste sobre fondo claro y validados con el script de paleta del método de visualización:

| Serie | Color |
|---|---|
| DQN, PPO | #B5552F |
| Double DQN | #00839E |
| (s, S) | #A87A00 |
| Aleatorio | #7A776B |

Las parejas pasan la separación para daltonismo y el contraste. El turquesa y el ámbar quedan en el límite del piso de croma, por eso cada gráfica lleva leyenda y, cuando hay pocas series, etiqueta directa; la identidad nunca depende solo del color. El texto de valores y leyendas usa siempre tinta carbón.

## Tipografía

| Rol | Fuente |
|---|---|
| Títulos | Fraunces, serif de ejes variables |
| Texto | IBM Plex Sans |
| Datos, telemetría, código | IBM Plex Mono |

Las cifras usan punto decimal, igual que el formato es-PE.

## Componentes

- **Paneles** con borde fino y sombra mínima, radio de 6 px.
- **Lecturas de telemetría** en rejilla monoespaciada, como un instrumento.
- **Pestañas** con rol ARIA `tab`, subrayado en terracota.
- **Íconos** SVG propios de trazo fino, sin bibliotecas de emojis.
- **Avisos** en ámbar cuando los parámetros del laboratorio difieren de los de entrenamiento.

## Movimiento

Framer Motion solo para entradas de página y cambios de estado. Las animaciones del lienzo lunar y del almacén siguen el reloj de la simulación, 50 cuadros por segundo en LunarLander y un día por paso en inventarios.
