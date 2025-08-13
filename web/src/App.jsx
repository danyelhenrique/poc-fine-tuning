import { useState } from 'react';

export default function App() {
  const [text, setText] = useState('esqueci minha senha');
  const [result, setResult] = useState(null);

  async function submit(e) {
    e.preventDefault();
    const res = await fetch('/api/classify', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text }) });
    setResult(res.ok ? await res.json() : { error: 'texto inválido' });
  }

  return (
    <main>
      <h1>Classificador de chamados</h1>
      <form onSubmit={submit}>
        <textarea rows={3} value={text} onChange={(e) => setText(e.target.value)} aria-label="Chamado" />
        <button>Classificar</button>
      </form>
      {result?.error && <p className="err">{result.error}</p>}
      {result?.label && (
        <>
          <h2>{result.label} {result.revisar && '(revisar)'}</h2>
          {Object.entries(result.probabilidades).map(([k, v]) => (
            <p key={k}>{k}: <progress value={v} max={1} /> {Math.round(v * 100)}%</p>
          ))}
        </>
      )}
    </main>
  );
}
