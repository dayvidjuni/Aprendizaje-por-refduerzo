# Progreso

Estado al 12 de diciembre de 2026.

## Completado

- [x] DQN y Double DQN desde cero en PyTorch, con memoria de repetición, red objetivo, ε-greedy y manejo correcto de terminated y truncated
- [x] Entrenamiento de 600 episodios, 5 semillas por algoritmo, checkpoints 0 a 600 y reanudación verificada
- [x] Evaluación greedy, agente aleatorio, análisis de sobreestimación y pruebas estadísticas
- [x] Entorno de inventarios propio, validado con `check_env`
- [x] PPO en tres escenarios con tres semillas, (s, S) ajustada en escenarios independientes, evaluación pareada y de robustez
- [x] API FastAPI y aplicación React con siete páginas y cinco modos del laboratorio lunar
- [x] Almacén isométrico, avisos de parámetros fuera de entrenamiento, exportación CSV
- [x] 29 pruebas de backend y 6 de interfaz, todas aprobadas
- [x] 14 figuras a 300 ppp, tablas, 16 capturas reales de la aplicación
- [x] Ensayo completo, metodología, fórmulas, referencias verificadas, limitaciones, registro de entrenamientos
- [x] Guía de exposición

## Pendiente para el estudiante

- [ ] Completar nombre y código en la portada del ensayo, donde dice [completar nombre y código]
- [ ] Revisar el ensayo y ajustar el formato a la plantilla del docente al pasarlo a Word

## Bloqueos e incidencias

- **Documento del docente no encontrado.** La especificación menciona un documento PDF con los retos; en el equipo solo se encontró el sílabo del curso. El trabajo se basó en la especificación recibida. Si el documento contiene requisitos adicionales, habrá que revisarlos.
- **Caché de npm bloqueada.** `npm install` falló con ECOMPROMISED en la caché global; se usó una caché temporal sin modificar la configuración global.
- **Error al serializar repeticiones.** Un booleano de NumPy no era serializable a JSON; se corrigió y se regeneraron solo las repeticiones.
- **GitHub CLI no instalado.** La publicación se hace con git directamente.
