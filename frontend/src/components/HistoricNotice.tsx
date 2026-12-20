import { Link } from 'react-router-dom'

export default function HistoricNotice({ detail }: { detail: string }) {
  return (
    <div className="notice info" role="note" style={{ margin: '12px 0' }}>
      <strong>Experimento histórico.</strong> {detail} Los modelos corregidos, seleccionados por validación independiente, están en{' '}
      <Link to="/experimentos">Experimentos v2</Link>.
    </div>
  )
}
