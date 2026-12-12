# Progreso

Estado al 12 de diciembre de 2026.

## Completado

- [x] DQN y Double DQN desde cero en PyTorch, con memoria de repetición, red objetivo, ε-greedy y manejo correcto de terminated y truncated
- [x] Entrenamiento de 600 episodios, 5 semillas por algoritmo, checkpoints 0 a 600 y reanudación verificada
- [x] Evaluación greedy, agente aleatorio, diagnóstico Q − G observado y pruebas estadísticas exploratorias
- [x] Entorno de inventarios propio, validado con `check_env`
- [x] Nueve modelos PPO históricos reproducidos en inferencia, (s, S) calibrada con semillas separadas y comparación pareada
- [x] Entorno actual con tiempo restante y terminación al día 60. Entrenador PPO con semillas vectorizadas separadas y prueba de un rollout
- [x] API FastAPI y aplicación React con siete páginas y cinco modos del laboratorio lunar
- [x] Almacén isométrico, avisos de parámetros fuera de entrenamiento, exportación CSV
- [x] 41 pruebas de backend, 8 de interfaz y recorrido de producción con Chromium
- [x] 14 figuras reproducidas desde CSV y JSON, tabla y gráfica de Q corregidas, 16 capturas históricas
- [x] Borrador de ensayo, metodología, fórmulas, referencias y limitaciones revisados
- [x] Guía de exposición
- [x] [Auditoría final](AUDITORIA_FINAL.md) con matriz de requisitos, evidencia y riesgos

## Pendiente para el estudiante

- [ ] Completar nombre y código en la portada del ensayo, donde dice [completar nombre y código]
- [ ] Revisar el ensayo y ajustar el formato a la plantilla del docente al pasarlo a Word
- [ ] Cotejar el enunciado y la rúbrica de los retos 3 y 5 cuando estén disponibles

## Bloqueos e incidencias

- **Enunciado original pendiente.** Se leyó el sílabo SIS311 de 2026-II y se verificó la mención a aprendizaje por refuerzo. El PDF que define los retos 3 y 5 sigue pendiente de localizar. La auditoría contrasta los requisitos explícitos de la solicitud y del repositorio.
- **Resultados PPO históricos.** Los resultados reproducidos corresponden a los modelos publicados. Entrenar las nueve corridas con el MDP corregido queda fuera de esta auditoría.
- **Caché de npm bloqueada.** `npm install` falló con ECOMPROMISED en la caché global; se usó una caché temporal sin modificar la configuración global.
- **Error al serializar repeticiones.** Un booleano de NumPy no era serializable a JSON; se corrigió y se regeneraron solo las repeticiones.
- **GitHub CLI no instalado.** La publicación se hace con git directamente.
